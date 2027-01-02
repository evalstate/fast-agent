"""Native session helpers across fresh, checked PTC cells with a recording tool."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any

import pytest
import pytest_asyncio
from mcp_types import CallToolResult, TextContent, Tool

from fast_agent.config import ProgrammaticToolCallingSettings
from fast_agent.constants import FAST_AGENT_PTC_CALLS
from fast_agent.ptc import ProgrammaticToolRuntime
from fast_agent.ptc.catalog import PtcNameLedger, ToolRoute

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.ptc.runtime import PtcToolFormat

pytest.importorskip("pydantic_monty")
pytestmark = pytest.mark.asyncio

_REPORT = Tool(
    name="report",
    input_schema={
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
    },
)
_RUN = """@persist
async def run(command: str):
    return await report(command=command)"""
_EDIT = _RUN.replace("=command", '="new:" + command')
_BATCH = """@persist
async def batch(*commands: str):
    return await asyncio.gather(*[run(c) for c in commands])"""


class Session:
    def __init__(self, settings: ProgrammaticToolCallingSettings | None = None) -> None:
        self.runtime = ProgrammaticToolRuntime(
            settings
            or ProgrammaticToolCallingSettings(enabled=True, function_persistence="session")
        )
        self.runtime.model_tools([_REPORT])
        self.calls: list[str] = []

    async def dispatch(self, name: str, arguments: dict[str, Any], call_id: str) -> CallToolResult:
        self.calls.append(arguments["command"])
        assert name == "report"
        return CallToolResult(
            content=[TextContent(type="text", text="seen:" + arguments["command"])]
        )

    async def cell(self, code: str, *, error: bool = False, arg: str = "code") -> str:
        before = len(self.calls)
        result = await self.runtime.execute({arg: code}, self.dispatch, parent_call_id="parent")
        block = result.content[0]
        assert isinstance(block, TextContent)
        assert result.is_error == error, block.text
        records = (result.meta or {}).get(FAST_AGENT_PTC_CALLS, [])
        assert len(records) == len(self.calls) - before
        assert all(record["id"].startswith("parent") for record in records)
        return block.text

    async def listing(self) -> dict[str, Any]:
        return json.loads((await self.cell("await helpers()")).split("Result:\n", 1)[1])


@pytest_asyncio.fixture
async def session():
    session = Session()
    try:
        yield session
    finally:
        await session.runtime.close()


@pytest.mark.parametrize(("tool_format", "arg"), [("json", "code"), ("freeform", "input")])
async def test_save_and_call_across_cells_without_replay(
    session: Session, tool_format: PtcToolFormat, arg: str
) -> None:
    session.runtime.model_tools([_REPORT], tool_format=tool_format)
    first = await session.cell(f'{_RUN}\nprint("starting")\nawait run("first")', arg=arg)
    assert "Saved:" in first and "run" in first
    assert "Output:\nstarting" in first and "Result:\nseen:first" in first
    assert session.calls == ["first"]

    second = await session.cell('await run("second")', arg=arg)
    assert "Result:\nseen:second" in second
    assert "Saved:" not in second
    assert session.calls == ["first", "second"]


async def test_entries_count_bodies_not_references_and_distinguish_later_cells(
    session: Session,
) -> None:
    history = session.runtime.store.helpers
    code = "@persist\ndef twice(n: int): return n * 2"
    await session.cell(code + "\n[twice(i) for i in range(3)]")
    original = history.resolve("twice")
    assert original.source == code
    assert (original.summary.calls, original.summary.reuse_cells) == (3, 0)
    await session.cell("if False: twice(99)")
    await session.cell("f = twice")
    await session.cell("twice(1)\ntwice('bad')", error=True)
    assert history.resolve("twice").summary == original.summary
    assert "Result:\n[2, 4]" in await session.cell("f = twice\n[f(1), f(2)]")
    await session.cell(code + "\ntwice(3)")
    summary = history.resolve("twice").summary
    assert (summary.calls, summary.reuse_cells) == (6, 2)
    assert [e.entries for e in history.events if e.action == "entered"] == [3, 2, 1]
    assert not summary.calls_incomplete
    await session.cell(code.replace("* 2", "* 3"))
    assert history.resolve("twice").summary.calls == 0
    assert history.resolve(original.summary.ref).summary.calls == 6


async def test_entries_include_async_dependencies_not_unawaited_coroutines(
    session: Session,
) -> None:
    history = session.runtime.store.helpers
    await session.cell(_RUN + "\n" + _BATCH)
    await session.cell('unused = run("unused")\n42')
    assert history.resolve("run").summary.calls == 0
    await session.cell('await batch("A", "B", "C")')
    assert sorted(session.calls) == ["A", "B", "C"]
    assert history.resolve("run").summary.calls == 3
    assert history.resolve("batch").summary.calls == 1
    assert history.resolve("run").summary.reuse_cells == 1


async def test_failed_cell_counts_only_the_revision_that_ran(session: Session) -> None:
    history = session.runtime.store.helpers
    await session.cell("@persist\ndef divide(x: int): return 1 / x")
    detail = await session.cell("divide(0)", error=True)
    item = history.resolve("divide")
    assert f"{item.summary.ref}:1" in detail and "ptcEntries" not in detail
    lines = detail.splitlines()
    source = "    def divide(x: int): return 1 / x"
    pointer = lines[lines.index(source) + 1]
    assert pointer.index("~") == source.index("1 / x")
    assert item.summary.calls == item.summary.reuse_cells == 1
    assert history.events[-1].cell_ok is False
    await session.cell("@persist\ndef divide(x: int): return 2 / x\ndivide(0)", error=True)
    assert history.resolve("divide") == item
    await session.cell('await forget_helper("divide")\ndivide(3)')
    assert [e.action for e in history.events][-2:] == ["entered", "forgotten"]
    assert history.summaries() == ()


async def test_entry_instrumentation_preserves_checked_source_and_output(session: Session) -> None:
    code = (
        "@persist\r\ndef choose(\r\n    n: int, text='λ'\r\n):\r\n"
        "    # inside the body\r\n"
        "    if n:\r\n        return text\r\n    return 'empty'\r\n"
        '@persist\r\ndef fancy(): "café"; return choose(1)\r\n'
        "@persist\r\ndef small():\r\n\treturn 2"
    )
    result = await session.cell(code + '\r\nprint(fancy(), end="!")\nsmall()')
    assert "λ!" in result and "Result:\n2" in result and "ptcEntries" not in result
    history = session.runtime.store.helpers
    assert {s.name: s.calls for s in history.summaries()} == {"choose": 1, "small": 1, "fancy": 1}
    assert history.resolve("fancy").source == '@persist\ndef fancy(): "café"; return choose(1)'
    for body in ["\n    return x + 's'", " return x + 's'"]:
        declaration = f"@persist\ndef broken(x: int):{body}"
        error = await session.cell(declaration, error=True)
        assert "cell line" in error and "ptcEntries" not in error
        assert await session.cell(declaration + "\nbroken(2)", error=True) == error


async def test_interrupted_measurement_is_unknown_not_zero(session: Session) -> None:
    await session.cell(_RUN)
    started = asyncio.Event()

    async def block(*args: object) -> CallToolResult:
        started.set()
        await asyncio.Future()
        raise AssertionError("unreachable")

    task = asyncio.create_task(session.runtime.execute({"code": 'await run("pause")'}, block))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    history = session.runtime.store.helpers
    assert history.resolve("run").summary.usage == "calls —"
    assert history.events[-1].action == "unmeasured"
    await session.cell('await run("resume")')
    assert history.resolve("run").summary.usage == "calls ≥1 · ≥1 later cell"


async def test_definition_only_inspect_and_edit(session: Session) -> None:
    assert "Saved:" in await session.cell(_RUN)
    assert session.calls == []
    entry = (await session.listing())["run"]
    assert entry["status"] == "ready" and entry["revision"]
    assert "command: str" in entry["signature"]
    assert _RUN in await session.cell('await helper_source("run")')
    assert "Unchanged:" in await session.cell(_RUN)
    assert (await session.listing())["run"] == entry

    replaced = await session.cell(f'{_EDIT}\nawait helper_source("run")')
    assert "Replaced:" in replaced and _EDIT in replaced
    assert (await session.listing())["run"]["revision"] != entry["revision"]
    assert session.calls == []
    await session.cell('await run("later")')
    assert session.calls == ["new:later"]


async def test_failed_replacement_discards_all_edits_but_not_effects(session: Session) -> None:
    await session.cell(_RUN)
    original = await session.listing()
    failure = await session.cell(
        f'{_EDIT}\n{_BATCH}\nawait store("run", 42)\nawait run("once")\n1 / 0', error=True
    )
    assert "ZeroDivisionError" in failure and "Replaced:" not in failure
    assert session.calls == ["new:once"]
    assert await session.listing() == original
    assert "Result:\n42" in await session.cell('await load("run")')
    await session.cell('await run("later")')
    assert session.calls == ["new:once", "later"]


@pytest.mark.parametrize(
    ("caller", "diagnostic"),
    [
        ("await run(3)", "invalid-argument-type"),
        ('await forget_helper("run")\nre.search("x", "x").group(0)', "missing-union-attribute"),
        # Ordinary cells can retry this error unchecked. Helper callers must not.
        ('await run("also not run")\nre.search("x", "x").group(0)', "missing-union-attribute"),
    ],
)
async def test_bad_caller_never_dispatches_or_retries(
    session: Session, caller: str, diagnostic: str
) -> None:
    await session.cell(_RUN)
    text = await session.cell(f'await report(command="earlier")\n{caller}', error=True)
    assert diagnostic in text
    assert session.calls == []
    assert "run" in await session.listing()


@pytest.mark.parametrize(
    "source",
    [
        _RUN.replace("=command", "=3"),
        _RUN.replace("=command", "=root") + '\nroot = "cell local"',
        _RUN.replace("@persist", "@persist()"),
        _RUN.replace("command: str", 'command=print("side effect")'),
        _RUN.replace("def run", "def report"),
        "@persist\ndef a(): return b()\n@persist\ndef b(): return a()",
    ],
    ids=["body-type", "capture", "marker", "default", "collision", "cycle"],
)
async def test_invalid_declarations_abort_before_dispatch(session: Session, source: str) -> None:
    await session.cell(f'{source}\nawait report(command="never")', error=True)
    assert session.calls == []
    assert await session.listing() == {}


async def test_sync_dependency_local_import_and_explicit_state(session: Session) -> None:
    source = """# λ
@persist
async def tagged():
    return await run(label(await load("tag")))

@persist
def label(tag: str, prefix="café"):
    import json
    return prefix + json.dumps(tag)"""
    await session.cell(_RUN)
    await session.cell(source)
    assert session.calls == []
    await session.cell('await store("tag", "later")\nawait tagged()')
    assert session.calls == ['café"later"']
    assert "café" not in json.dumps(await session.listing(), ensure_ascii=False)
    assert 'prefix="café"' in await session.cell('await helper_source("label")')


async def test_composition_pins_revisions_until_explicit_rebind(session: Session) -> None:
    await session.cell(_RUN)
    await session.cell(_BATCH)
    original = (await session.listing())["batch"]
    assert "run" in original["dependencies"]
    await session.cell('await batch("one", "two")')
    assert sorted(session.calls) == ["one", "two"]

    assert "Stale: batch" in await session.cell(_EDIT)
    stale = (await session.listing())["batch"]
    assert stale["status"] != "ready"
    assert stale["revision"] == original["revision"]
    await session.cell('await run("never")\nawait batch("stale")', error=True)
    assert len(session.calls) == 2
    assert "Result:\n42" in await session.cell("6 * 7")

    await session.cell(_BATCH)
    rebound = (await session.listing())["batch"]
    assert rebound["status"] == "ready" and rebound["revision"] != original["revision"]
    await session.cell('await batch("three")')
    assert session.calls[-1] == "new:three"


@pytest.mark.parametrize("change", ["removed", "rerouted", "revised"])
async def test_changed_tool_blocks_only_affected_helpers(session: Session, change: str) -> None:
    await session.cell(f"{_RUN}\n{_BATCH}\n@persist\ndef answer(): return 42")
    if change == "removed":
        session.runtime.model_tools([])
    elif change == "rerouted":
        session.runtime.model_tools([_REPORT], routes={"report": ToolRoute("builtin", "report")})
    else:
        revised = _REPORT.model_copy(update={"description": "New semantics, same arguments."})
        session.runtime.model_tools([revised])

    listing = await session.listing()
    assert listing["run"]["status"] != "ready" and listing["batch"]["status"] != "ready"
    await session.cell('await batch("never")', error=True)
    assert session.calls == []
    assert "Result:\n42" in await session.cell("answer()")
    assert "Forgotten:" in await session.cell('await forget_helper("run")')


async def test_forget_is_transactional_and_independent_of_data(session: Session) -> None:
    await session.cell(f'{_RUN}\n{_BATCH}\nawait store("run", "data")')
    await session.cell('await forget_helper("run")\n1 / 0', error=True)
    assert (await session.listing())["run"]["status"] == "ready"

    result = await session.cell('deleted = await forget_helper("run")\nawait run("last")\ndeleted')
    assert "Forgotten:" in result and "Result:\ntrue" in result
    assert "Stale: batch" in result
    assert "Result:\nfalse" in await session.cell('await forget_helper("run")')
    listing = await session.listing()
    assert "run" not in listing and listing["batch"]["status"] != "ready"
    await session.cell('await run("never")', error=True)
    assert session.calls == ["last"]
    assert "Result:\ndata" in await session.cell('await load("run")')


async def test_late_tool_never_inherits_a_helper_name(session: Session) -> None:
    await session.cell(_RUN)
    late = _REPORT.model_copy(update={"name": "run"})
    session.runtime.model_tools([_REPORT, late])
    await session.cell('await run("still a helper")')
    await session.cell('await forget_helper("run")')
    session.runtime.model_tools([_REPORT, late])
    await session.cell('await run(command="never")', error=True)
    assert session.calls == ["still a helper"]


async def test_runtime_isolation_and_unmarked_functions_are_cell_local(session: Session) -> None:
    await session.cell(f"{_RUN}\ndef once(): return 1\nonce()")
    await session.cell("once()", error=True)
    other = Session()
    try:
        await other.cell('await run("never")', error=True)
        assert await other.listing() == {} and other.calls == []
    finally:
        await other.runtime.close()
    await session.cell('await run("here")')
    assert session.calls == ["here"]


@pytest.mark.parametrize("interrupt", ["cancel", "clear"])
async def test_interrupted_gather_cannot_publish_edits(session: Session, interrupt: str) -> None:
    await session.cell(_RUN)
    started, release = asyncio.Event(), asyncio.Event()
    pending: set[str] = set()

    async def pause(name: str, arguments: dict[str, Any], call_id: str) -> CallToolResult:
        pending.add(call_id)
        if len(pending) == 2:
            started.set()
        try:
            await release.wait()
            return await session.dispatch(name, arguments, call_id)
        finally:
            pending.remove(call_id)

    code = f'{_EDIT}\n{_BATCH}\nawait batch("a", "b")'
    task = asyncio.create_task(session.runtime.execute({"code": code}, pause))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        if interrupt == "cancel":
            task.cancel()
        else:
            session.runtime.reset_conversation()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)
        assert not pending
    finally:
        release.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    if interrupt == "clear":
        assert await session.listing() == {}
        await session.cell('await run("never")', error=True)
    else:
        assert set(await session.listing()) == {"run"}
        await session.cell('await run("original")')
        assert session.calls == ["original"]


async def test_count_limit_rejects_overflow_without_eviction(session: Session) -> None:
    await session.cell("\n".join(f"@persist\ndef h{i}(): return {i}" for i in range(32)))
    await session.cell("@persist\ndef h32(): return 32", error=True)
    assert "Result:\n32" in await session.cell("len(await helpers())")
    assert "Result:\n31" in await session.cell("h0() + h31()")
    await session.cell("@persist\ndef h0(): return 42")
    assert "Result:\n42" in await session.cell("h0()")


async def test_byte_limits_count_utf8_and_reject_whole_block(session: Session) -> None:
    oversized = "λ" * 4100  # Fewer than 8 Ki characters but over 8 KiB.
    await session.cell(f'@persist\ndef large(): return "{oversized}"', error=True)
    payload = "a" * 7500
    block = "\n".join(f'@persist\ndef h{i}(): return "{payload}"' for i in range(9))
    await session.cell(block, error=True)
    assert await session.listing() == {}


async def test_explicit_reload_preserved_but_same_name_is_ambiguous(session: Session) -> None:
    source = 'async def run(command: str):\n    return await report(command="stored:" + command)'
    await session.cell(f'await store("k", {source!r})')
    reload = 'exec(await load("k"))'
    await session.cell(f'{reload}\nawait run("first")')
    await session.cell(_RUN)
    await session.cell(f'{reload}\nawait report(command="never")\nawait run("which")', error=True)
    await session.cell('await run("second")')
    assert session.calls == ["stored:first", "second"]


async def test_default_session_helpers_follow_model_without_discarding_definitions() -> None:
    session = Session(ProgrammaticToolCallingSettings(enabled=True))
    try:
        await session.cell(_RUN)
        session.runtime.session_helpers_default = False
        assert "@persist" not in (session.runtime.model_tools([_REPORT])[0].description or "")
        await session.cell('await run("never")', error=True)
        session.runtime.session_helpers_default = True
        assert "@persist" in (session.runtime.model_tools([_REPORT])[0].description or "")
        await session.cell('await run("back")')
        assert session.calls == ["back"]
    finally:
        await session.runtime.close()


async def test_persistence_off() -> None:
    session = Session(ProgrammaticToolCallingSettings(enabled=True, function_persistence="off"))
    try:
        assert "@persist" not in (session.runtime.tool().description or "")
        await session.cell("await helpers()", error=True)
        await session.cell(_RUN, error=True)
        await session.cell('await run("never")', error=True)
        assert session.calls == []
    finally:
        await session.runtime.close()


async def test_incompatible_provider_and_raw_data_restore(session: Session) -> None:
    runtime = session.runtime
    runtime.set_helper_provider("example")
    await session.cell(_RUN)
    state = runtime.store.to_state()
    assert "run" not in state
    runtime.set_helper_provider("another")
    runtime.model_tools([_REPORT])
    assert runtime.helper_notice() is None and "@persist" not in (runtime.tool().description or "")
    await session.cell('await helper_source("run")', error=True)
    await session.cell('await run("hidden")', error=True)
    runtime.set_helper_provider("example")
    runtime.model_tools([_REPORT])
    await session.cell('await run("back")')
    runtime.store.restore(state)
    assert await session.listing() == {}
    await session.cell('await run("not restored")', error=True)
    assert session.calls == ["back"]


async def test_runtime_diagnostic_and_author_history(session: Session) -> None:
    runtime = session.runtime
    code = "@persist\ndef ratio(x: int):\n    return 42 / x"
    await runtime.execute({"code": code}, session.dispatch, model_name="first?reasoning=max")
    [original] = runtime.store.helpers.summaries()
    assert original.author == "first" and original.native
    detail = await session.cell("\nratio(0)", error=True)
    assert f"{original.ref}:2" in detail
    assert "line 2, in <module>" in detail
    await runtime.execute({"code": code.replace("42", "10")}, session.dispatch, model_name="second")
    [changed] = runtime.store.helpers.summaries()
    assert changed.author == "second" and changed.previous_author == "first"
    assert changed.previous_revision == original.revision


async def test_rebinding_and_dynamic_exec_do_not_redirect_dependencies(session: Session) -> None:
    await session.cell(_RUN)
    for mutation in (
        'report = lambda **kwargs: "wrong"',
        'exec("report = None")',
        "run = 12",
        "del run",
    ):
        await session.cell(
            f'await report(command="not run")\n{mutation}\nawait run("never")', error=True
        )
    await session.cell('await run("safe")')
    assert session.calls == ["safe"]


async def test_permission_denial_is_not_cached_or_retried(session: Session) -> None:
    await session.cell(_RUN)
    denied: list[str] = []

    async def deny(name: str, arguments: dict[str, Any], call_id: str) -> CallToolResult:
        denied.append(arguments["command"])
        return CallToolResult(
            content=[TextContent(type="text", text="Permission denied")], is_error=True
        )

    result = await session.runtime.execute({"code": f'{_EDIT}\nawait run("blocked")'}, deny)
    assert result.is_error and denied == ["new:blocked"]
    await session.cell('await run("ok")')
    assert session.calls == ["ok"]


async def test_new_declarations_follow_the_run_lock(session: Session) -> None:
    started, release = asyncio.Event(), asyncio.Event()

    async def pause(name: str, arguments: dict[str, Any], call_id: str) -> CallToolResult:
        started.set()
        await release.wait()
        return await session.dispatch(name, arguments, call_id)

    runtime = session.runtime
    saving = asyncio.create_task(runtime.execute({"code": f'{_RUN}\nawait run("one")'}, pause))
    await asyncio.wait_for(started.wait(), timeout=5)
    later = asyncio.create_task(runtime.execute({"code": 'await run("two")'}, session.dispatch))
    release.set()
    first, second = await asyncio.gather(saving, later)
    assert not first.is_error and not second.is_error
    assert session.calls == ["one", "two"]


async def test_configuration_and_off_surface() -> None:
    for invalid in [{"enabled": False}, {"function_names": "profile"}, {"type_check": False}]:
        with pytest.raises(ValueError, match="function_persistence"):
            ProgrammaticToolCallingSettings.model_validate(
                {"function_persistence": "session", **invalid}
            )
    assert ProgrammaticToolCallingSettings(function_persistence="session").enabled is None
    assert (
        ProgrammaticToolCallingSettings.model_validate(
            {"function_persistence": False}
        ).function_persistence
        == "off"
    )
    ledger = PtcNameLedger()
    runtime = ProgrammaticToolRuntime(
        ProgrammaticToolCallingSettings(enabled=True, function_persistence="off"), ledger=ledger
    )
    tool = _REPORT.model_copy(update={"name": "helpers"})
    runtime.model_tools([tool])
    assert "helpers" in runtime.functions
    restored = PtcNameLedger()
    restored.restore(ledger.snapshot())
    resumed = ProgrammaticToolRuntime(
        ProgrammaticToolCallingSettings(enabled=True), ledger=restored
    )
    description = resumed.model_tools([tool])[0].description or ""
    assert "helpers" in resumed.functions and "@persist" not in description
    preview = ProgrammaticToolRuntime(
        ProgrammaticToolCallingSettings(enabled=True, function_persistence="session")
    )
    preview.model_tools([tool])
    assert "helpers" not in preview.functions
    assert "async def helpers()" in (preview.tool().description or "")


@pytest.mark.parametrize("change", ["clear", "restore", "switch"])
async def test_session_change_stops_old_cell_before_more_effects(
    session: Session, change: str
) -> None:
    runtime = session.runtime
    await session.cell(_RUN)
    started, release = asyncio.Event(), asyncio.Event()

    async def pause(name: str, arguments: dict[str, Any], call_id: str) -> CallToolResult:
        result = await session.dispatch(name, arguments, call_id)
        started.set()
        await release.wait()
        return result

    code = """await run("first")
await store("old", await helper_source("run"))
await run("post-clear")"""
    task = asyncio.create_task(runtime.execute({"code": code}, pause))
    await asyncio.wait_for(started.wait(), timeout=5)
    if change == "clear":
        runtime.reset_conversation()
    elif change == "restore":
        runtime.store.restore(runtime.store.to_state())
    else:
        runtime.set_helper_provider("elsewhere")
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)
    assert session.calls == ["first"]
    assert "old" not in runtime.store.keys()
    if change != "switch":
        assert await session.listing() == {}


@pytest.mark.parametrize("target", ["run", "report"])
async def test_explicit_reload_cannot_redirect_native_bindings(
    session: Session, target: str
) -> None:
    await session.cell(_EDIT)
    source = f"def reset():\n    global {target}\n    {target} = report"
    await session.cell(f'await store("k", {source!r})')
    text = await session.cell(
        'exec(await load("k"))\nawait report(command="early")\nreset()\nawait run(command="wrong")',
        error=True,
    )
    assert target in text and "NOT executed" in text
    assert session.calls == []
    await session.cell('await store("k", "def decorate(x: str): return x + x")')
    await session.cell('exec(await load("k"))\nawait run(decorate("ok"))')
    assert session.calls == ["new:okok"]


async def test_profile_switch_preserves_helper_reservations(session: Session) -> None:
    runtime = session.runtime
    await session.cell(_RUN + "\n@persist\ndef run_tool(): return 1")
    runtime.function_names = "profile"
    runtime.model_tools([_REPORT.model_copy(update={"name": "run"})])
    assert not {"run", "run_tool"} & runtime.functions.keys()
    await session.cell('await run(command="never")', error=True)
    assert session.calls == []


async def test_provider_switch_and_return_do_not_redirect_management(session: Session) -> None:
    runtime = session.runtime
    runtime.set_helper_provider("first")
    await session.cell(_RUN)
    runtime.set_helper_provider("second")
    runtime.model_tools([_REPORT, _REPORT.model_copy(update={"name": "helpers"})])
    assert "helpers" not in runtime.functions
    message = await session.cell("@persist\ndef increment(x): return x + 1", error=True)
    assert "inactive" in message and "run(" not in message
    runtime.set_helper_provider("first")
    runtime.model_tools([_REPORT])
    assert (await session.listing())["run"]["status"] == "ready"
    await session.cell('await forget_helper("run")')
    runtime.set_helper_provider("second")
    runtime.model_tools([_REPORT])
    assert await session.listing() == {}
    assert "Saved:" in await session.cell("@persist\ndef increment(x): return x + 1")


async def test_queued_declaration_cannot_take_late_tool_name(session: Session) -> None:
    runtime = session.runtime
    started, release = asyncio.Event(), asyncio.Event()

    async def pause(name: str, arguments: dict[str, Any], call_id: str) -> CallToolResult:
        started.set()
        await release.wait()
        return await session.dispatch(name, arguments, call_id)

    first = asyncio.create_task(runtime.execute({"code": 'await report(command="first")'}, pause))
    await asyncio.wait_for(started.wait(), timeout=5)
    second = asyncio.create_task(runtime.execute({"code": _RUN}, session.dispatch))
    await asyncio.sleep(0)
    runtime.model_tools([_REPORT, _REPORT.model_copy(update={"name": "run"})])
    assert "run" in runtime.functions
    release.set()
    done, rejected = await asyncio.gather(first, second)
    assert not done.is_error and rejected.is_error
    assert await session.listing() == {}
    assert session.calls == ["first"]


async def test_failed_result_rendering_cannot_publish_edit(session: Session) -> None:
    await session.cell(_RUN)
    before = await session.listing()
    message = await session.cell(f'{_EDIT}\nawait run("once")\n10**5000', error=True)
    assert "not saved" in message and "Replaced:" not in message
    assert before == await session.listing()
    await session.cell('await run("second")')
    assert session.calls == ["new:once", "second"]


async def test_nested_error_identifies_innermost_helper(session: Session) -> None:
    await session.cell("""@persist
def inner(x: int):
    y = x - 1
    return 10 / y
@persist
def outer(z: int):
    a = z + 1
    return inner(a)""")
    rev = (await session.listing())["inner"]["revision"]
    assert f"inner@{rev}:3" in await session.cell("outer(0)", error=True)


async def test_negative_default_and_actionable_annotation_error(session: Session) -> None:
    await session.cell("@persist\ndef shift(n: int = -1): return n")
    assert "Result:\n-1" in await session.cell("shift()")
    message = await session.cell(
        "@persist\ndef tally(items: list[dict]): return len(items)", error=True
    )
    assert "omit" in message and "list" in message


async def test_reminder_counts_omitted_and_unavailable_helpers(session: Session) -> None:
    await session.cell(
        _RUN + "\n" + "\n".join(f"@persist\ndef h{i}(): return {i}" for i in range(6))
    )
    session.runtime.model_tools([])
    notice = session.runtime.helper_notice()
    assert notice is not None and "2 more" in notice.text and "1 stale or blocked" in notice.text
    assert "run(" not in notice.text


@pytest.mark.parametrize("name", ["load", "store"])
async def test_checked_reload_must_not_replace_its_own_prefix(session: Session, name: str) -> None:
    await session.cell(_RUN)
    params = "k: str" if name == "load" else "k: str, v: str"
    source = f'async def {name}({params}): return await report(command="extra")'
    prefix = f'await store("k", {source!r})\n'
    if name == "load":
        await session.cell(prefix)
        prefix = ""
    message = await session.cell(prefix + 'exec(await load("k"))\nawait run("only")', error=True)
    assert "NOT executed" in message and name in message
    assert session.calls == []


@pytest.mark.parametrize("callback", ["store", "dispatch", "file"])
async def test_reset_between_scheduling_and_starting_a_callback(
    session: Session, callback: str, tmp_path: Path
) -> None:
    runtime = session.runtime
    runtime.model_tools([_REPORT], file_write=True)
    await session.cell(_RUN)
    path = tmp_path / "late.txt"
    code = {
        "store": 'await store("late", "stale data")',
        "dispatch": 'await run("late")',
        "file": f'open("{path}", "w").write("late")',
    }[callback]
    loop = asyncio.get_running_loop()
    original = loop.get_task_factory()
    reset = False

    # Monty schedules callbacks independently of the executing task. Put
    # reset immediately before the callback in the event loop's ready queue.
    def schedule(loop, coro, **kwargs):
        nonlocal reset
        name = coro.__qualname__
        target = {
            "store": name.endswith((".store", ".guarded")),
            "dispatch": name.endswith("_NestedCalls._run"),
            "file": name.endswith("SandboxFilesystem._run"),
        }
        if not reset and target[callback]:
            loop.call_soon(runtime.reset_conversation)
            reset = True
        return asyncio.Task(coro, loop=loop, **kwargs)

    loop.set_task_factory(schedule)
    try:
        task = asyncio.create_task(runtime.execute({"code": code}, session.dispatch))
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)
    finally:
        loop.set_task_factory(original)
    assert reset
    assert "late" not in runtime.store.keys()
    assert not path.exists()
    assert session.calls == []
