"""Exercise the terminal slash path against a real, checked PTC runtime."""

from __future__ import annotations

import json
import os
import re
import tempfile
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import pytest_asyncio

from fast_agent.commands.context import StaticAgentProvider
from fast_agent.config import ProgrammaticToolCallingSettings, Settings
from fast_agent.ptc import ProgrammaticToolRuntime
from fast_agent.ptc.helper_history import HelperCell
from fast_agent.ptc.helper_syntax import parse_cell
from fast_agent.ui.live.command_io import LiveCommandIO, dispatch_live_slash_command
from fast_agent.ui.prompt.completer import CompletionEngine

if TYPE_CHECKING:
    from pathlib import Path

    from mcp_types import CallToolResult

    from fast_agent.commands.results import CommandMessage

pytestmark = pytest.mark.asyncio

_SOURCE = 'async def run(n: int, *, token="private-default"):\n    return n * 2'
_LOAD = 'exec(await load("helper"))\nawait run(21)'


def _save(source: str = _SOURCE, key: str = "helper") -> str:
    return f"await store({key!r}, {source!r})"


@pytest_asyncio.fixture
async def runtime():
    sandbox = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(enabled=True))
    sandbox.model_tools([])
    try:
        yield sandbox
    finally:
        await sandbox.close()


@pytest.fixture
def provider(runtime):
    return StaticAgentProvider(
        {
            "main": SimpleNamespace(ptc_enabled=True, ptc_store=runtime.store),
            "other": SimpleNamespace(ptc_enabled=False),
        }
    )


@pytest.fixture
def command(provider):
    async def dispatch(line: str, agent: str = "main") -> str:
        messages: list[CommandMessage] = []
        result = await dispatch_live_slash_command(
            line,
            prompt_provider=provider,
            current_agent=agent,
            available_agents=["main", "other"],
            io=LiveCommandIO(settings=Settings(), emit_callback=messages.append),
        )
        assert result.handled and not result.send_message
        assert messages and all(message.channel != "error" for message in messages)
        return "\n".join(message.plain_text() for message in messages)

    return dispatch


async def _cell(
    rt: ProgrammaticToolRuntime, code: str, *, model: str = "first", error: bool = False
) -> None:
    async def no_tools(*_args: object) -> CallToolResult:
        pytest.fail("unexpected nested tool dispatch")

    result = await rt.execute({"code": code}, no_tools, model_name=model)
    assert result.is_error == error, result.content


async def test_list_log_and_source_are_local_and_reload_is_not_invocation(runtime, command) -> None:
    assert "No stored helpers" in await command("/helpers")
    await _cell(runtime, f"{_save()}\n{_LOAD}\nawait run(22)", model="first?secret=redacted")
    assert "0 reloads" in await command("/helpers")
    await _cell(runtime, 'await load("helper")')
    await _cell(runtime, _LOAD.replace("21", '"bad"'), error=True)
    await _cell(runtime, _LOAD + "\nawait run(23)", model="second")
    before = runtime.store.to_state()
    listing = await command("/helpers list")
    assert "async run(n: int, *, token=…)" in listing and "key 'helper'" in listing
    assert "first" in listing and "1 reload" in listing
    log = await command("/helpers log run")
    assert "#1 · initial check" in log and "#4 · checked reload" in log and "second" in log
    assert "#2" not in log and "#3" not in log
    for private in ["private-default", "return n", "redacted"]:
        assert private not in listing + log + before.split('"helper_index"')[-1]
    assert await command("/helpers show run") == _SOURCE
    assert runtime.store.to_state() == before and await command("/helpers log") == log
    assert "Code mode is off" in await command("/helpers", "other")
    assert "Usage: /helpers" in await command("/helpers show")
    assert "No matching" in await command("/helpers show nowhere")


async def test_pins_and_diff_are_per_key_and_survive_literal_edits(runtime, command) -> None:
    await _cell(runtime, _save())
    (first,) = runtime.store.helpers.summaries()
    changed = _SOURCE.replace("* 2", "* 3")
    await _cell(runtime, _save(changed), model="editor")
    (latest,) = runtime.store.helpers.summaries()
    assert "editor" in await command("/helpers")
    assert await command("/helpers show run") == changed
    assert await command(f"/helpers show {first.ref[:10]}") == _SOURCE
    diff = await command("/helpers diff run")
    assert "-    return n * 2" in diff and "+    return n * 3" in diff
    assert await command(f"/helpers diff {first.ref} {latest.ref}") == diff
    assert first.ref in await command("/helpers log run")
    assert first.ref not in await command(f"/helpers log {latest.ref}")
    # Even identical source under a second key must not make a bare name select one arbitrarily.
    await _cell(runtime, _save(changed, "other"))
    ambiguous = await command("/helpers show run")
    assert "Ambiguous" in ambiguous and latest.ref in ambiguous
    assert "private-default" not in ambiguous
    assert await command(f"/helpers show {latest.ref}") == changed
    runtime.reset_conversation()
    assert "No matching" in await command(f"/helpers show {first.ref}")
    assert first.ref not in await command("/helpers log")


async def test_only_checked_live_literals_are_listed_and_restores_are_source_only(
    runtime, command
) -> None:
    await _cell(runtime, _save() + "\n" + _LOAD)
    checkpoint = runtime.store.to_state()
    await _cell(runtime, 'await store("helper", await load("helper"))')
    assert "No stored helpers" in await command("/helpers")
    assert "overwritten" in await command("/helpers log")
    runtime.store.restore(checkpoint)
    assert "restored · source only" in await command("/helpers")
    assert await command("/helpers show run") == _SOURCE
    assert "No activity" in await command("/helpers log")
    await _cell(runtime, _LOAD, error=True)
    await _cell(runtime, _save() + "\n" + _LOAD)
    assert "restored" not in await command("/helpers")


async def test_export_is_an_explicit_private_snapshot_not_an_input(
    runtime, command, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    await _cell(runtime, _save(key="../../somewhere"))
    await _cell(runtime, _save("def unrelated(): return 3", "other"))
    assert "Usage:" in await command("/helpers export run path")
    assert not list(tmp_path.iterdir())
    response = await command("/helpers export run")
    (root,) = tmp_path.iterdir()
    assert str(root) in response and _SOURCE not in response
    if os.name == "posix":
        assert root.stat().st_mode & 0o077 == 0
        assert all(path.stat().st_mode & 0o077 == 0 for path in root.rglob("*"))
    (source,) = root.glob("*/source.py.txt")
    assert source.read_bytes() == _SOURCE.encode()
    metadata = (source.parent / "manifest.json").read_text()
    assert json.loads(metadata)["key"] == "../../somewhere"
    events = (root / "events.jsonl").read_text()
    assert "stored" in events and "unrelated" not in events
    assert "private-default" not in events + metadata
    source.write_text("def changed(): return 0")
    assert await command("/helpers show run") == _SOURCE
    assert "No matching" in await command("/helpers show changed")


async def test_help_and_completions_refer_to_the_current_agent_only(
    runtime, provider, command
) -> None:
    assert "Inspect session and stored Python helpers" in await command("/commands helpers")
    assert "/helpers show" in await command("/helpers --help")
    await _cell(runtime, _save())

    def completions(agent: str, text: str) -> list[str]:
        engine = CompletionEngine(
            agents=["main", "other"], current_agent=agent, agent_provider=provider
        )
        return [item.text for item in engine.complete(text)]

    assert "helpers" in completions("main", "/hel")
    assert "diff" in completions("main", "/helpers ")
    choices = completions("main", "/helpers show ru")
    assert len(choices) == 1 and re.fullmatch(r"run(@[a-f0-9]+)?", choices[0])
    assert await command(f"/helpers show {choices[0]}") == _SOURCE
    assert not completions("other", "/helpers show ")
    await _cell(runtime, _save(key="duplicate"))
    choices = completions("main", "/helpers show ru")
    assert len(choices) == 2 and all("@" in ref for ref in choices)
    assert await command(f"/helpers show {choices[1]}") == _SOURCE


async def test_log_and_display_neutralize_terminal_controls(runtime, command) -> None:
    source = 'def label(x: "sensitive annotation", /, *rest, flag=True, **kw):\n    return x'
    await _cell(runtime, _save(source, "key\x1b[2J\ninjected"), model="model\x1b[2J")
    listing = await command("/helpers")
    assert "label(x, /, *rest, flag=…, **kw)" in listing
    assert "sensitive annotation" not in listing
    assert "\x1b" not in listing + await command("/helpers log")
    assert "\ninjected" not in listing


def _observe_native(
    runtime: ProgrammaticToolRuntime, cell: int, author: str, revision: str, source: str = _SOURCE
) -> None:
    (declaration,) = parse_cell(f"@persist\n{source}").declarations
    runtime.store.helpers.native_saved(
        HelperCell(cell, author),
        name=declaration.name,
        source=f"@persist\n{source}",
        signature=declaration.signature,
        revision=revision,
    )


async def test_native_observations_never_enable_calls_or_change_stored_helpers(
    runtime, command, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    await _cell(runtime, _save(key="run"))
    (stored,) = runtime.store.helpers.summaries()
    checkpoint = runtime.store.to_state()
    _observe_native(runtime, 2, "native-author", "a" * 64)
    native_ref = "run@aaaaaaaaaa"
    listing = await command("/helpers")
    assert "key 'run'" in listing and "native · native-author · callable" in listing
    for action in ("show", "log", "diff", "export"):
        warning = await command(f"/helpers {action} run")
        assert "Ambiguous" in warning and stored.ref in warning and native_ref in warning
    assert not list(tmp_path.iterdir())
    assert await command(f"/helpers show {stored.ref}") == _SOURCE
    assert await command(f"/helpers show {native_ref}") == f"@persist\n{_SOURCE}"
    assert native_ref not in await command(f"/helpers log {stored.ref}")
    assert stored.ref not in await command(f"/helpers log {native_ref}")
    assert runtime.store.to_state() == checkpoint
    await _cell(runtime, "await run(5)", error=True)
    await _cell(runtime, _LOAD.replace("helper", "run"))
    assert "1 reload" in await command("/helpers")
    runtime.store.helpers.native_forgotten(HelperCell(4, "editor"), "run")
    assert "forgotten" in await command("/helpers log")
    assert await command("/helpers show run") == _SOURCE
    assert native_ref not in await command("/helpers log run")
    assert runtime.store.to_state() == checkpoint


async def test_native_edit_history_and_private_export_are_inspection_only(
    runtime, command, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    history = runtime.store.helpers
    checkpoint = runtime.store.to_state()
    _observe_native(runtime, 1, "author", "a" * 64)
    _observe_native(runtime, 2, "other", "a" * 64)
    changed = _SOURCE.replace("* 2", "* 3")
    _observe_native(runtime, 3, "editor", "b" * 64, changed)
    history.native_entries(HelperCell(4, "consumer"), "run", "b" * 64, 3, cell_ok=True)
    history.native_status({"run": "stale: dependency changed"})
    listing = await command("/helpers")
    assert "calls 3" in listing and "1 later cell" in listing
    assert "editor · edited from author @aaaaaaaaaa" in listing
    assert "stale: dependency changed" in listing and "reload" not in listing
    log = await command("/helpers log run")
    assert "#1 · saved" in log and "#3 · replaced" in log and "other" not in log
    assert "#4 · entered ×3" in log and "consumer" in log
    assert "private-default" not in listing + log
    assert await command("/helpers show run@aa") == f"@persist\n{_SOURCE}"
    diff = await command("/helpers diff run")
    assert "-    return n * 2" in diff and "+    return n * 3" in diff
    assert await command("/helpers diff run@aa run@bb") == diff
    history.native_status({"run": "blocked: tool unavailable"})
    assert "blocked: tool unavailable" in await command("/helpers")
    assert "Exported 1" in await command("/helpers export run@bb")
    (root,) = tmp_path.iterdir()
    (source,) = root.glob("*/source.py.txt")
    assert source.read_text() == f"@persist\n{changed}"
    metadata = json.loads((source.parent / "manifest.json").read_text())
    assert metadata["native"] and metadata["status"] == "blocked: tool unavailable"
    assert metadata["calls"] == 3 and metadata["reuse_cells"] == 1
    assert metadata["previous_revision"] == "a" * 64 and metadata["author"] == "editor"
    events = (root / "events.jsonl").read_text()
    assert "editor" in events and "author" not in events
    assert "private-default" not in events + str(metadata)
    history.native_status({})
    assert "callable" in await command("/helpers")
    _observe_native(runtime, 4, "editor", "c" * 64, changed)
    assert "bindings changed" in await command("/helpers diff run")
    assert runtime.store.to_state() == checkpoint
    history.clear_native()
    assert "No matching" in await command("/helpers show run@aa")
    assert "No activity" in await command("/helpers log")
    assert "No stored helpers" in await command("/helpers")


async def test_native_pins_and_retention_are_independent_of_stored_history(
    runtime, command
) -> None:
    await _cell(runtime, _save(key="run"))
    await _cell(runtime, _save(_SOURCE.replace("* 2", "* 5"), key="run"))
    (stored,) = runtime.store.helpers.summaries()
    checkpoint = runtime.store.to_state()
    stored_log = await command("/helpers log run")
    stored_diff = await command("/helpers diff run")
    _observe_native(runtime, 3, "author", stored.revision[:10] + "a" * 54)
    assert "Ambiguous" in await command(f"/helpers show {stored.ref}")
    assert "* 5" in await command(f"/helpers show run@{stored.revision}")
    for n in range(4, 50):
        _observe_native(runtime, n, "editor", f"{n:064x}", _SOURCE.replace("* 2", f"* {n}"))
    assert "expired" in await command("/helpers")
    assert await command(f"/helpers diff {stored.ref}") == stored_diff
    runtime.store.helpers.native_forgotten(HelperCell(50), "run")
    _observe_native(runtime, 51, "new", "b" * 64)
    assert "No previous revision" in await command("/helpers diff run@bbb")
    runtime.store.helpers.clear_native()
    assert await command("/helpers log run") == stored_log
    assert runtime.store.to_state() == checkpoint


async def test_empty_helpers_copy_reflects_function_persistence_mode(runtime) -> None:
    session_settings = Settings(
        ptc=ProgrammaticToolCallingSettings(enabled=True, function_persistence="session")
    )
    provider = StaticAgentProvider(
        {
            "off": SimpleNamespace(ptc_enabled=True, ptc_store=runtime.store),
            "session": SimpleNamespace(
                ptc_enabled=True,
                ptc_store=runtime.store,
                context=SimpleNamespace(config=session_settings),
            ),
        }
    )

    async def run(line: str, agent: str, *, settings: Settings | None = None) -> str:
        messages: list[CommandMessage] = []
        result = await dispatch_live_slash_command(
            line,
            prompt_provider=provider,
            current_agent=agent,
            available_agents=["off", "session"],
            io=LiveCommandIO(settings=settings or Settings(), emit_callback=messages.append),
        )
        assert result.handled and not result.send_message
        return "\n".join(message.plain_text() for message in messages)

    off_list = await run("/helpers", "off")
    assert "No stored helpers" in off_list and "@persist" not in off_list
    assert "No stored helpers to export." in await run("/helpers export", "off")

    session_list = await run("/helpers", "session")
    assert "No session helpers" in session_list and "@persist" in session_list
    assert "No session helpers to export." in await run("/helpers export", "session")

    # Fallback to CommandContext.settings when the agent has no per-agent config.
    settings_list = await run("/helpers", "off", settings=session_settings)
    assert "No session helpers" in settings_list and "@persist" in settings_list


async def test_help_and_helpers_both_complete_without_a_second_tab() -> None:
    from fast_agent.ui.prompt.completion_adapter import CompletionAdapter, CompletionQuery

    adapter = CompletionAdapter(agents=["main"])
    for prefix, expected in [("/hel", "/help "), ("/helpe", "/helpers ")]:
        rows, _ = adapter.query(CompletionQuery(prefix))
        assert adapter.apply_candidate(prefix, len(prefix), rows, None)[0] == expected
