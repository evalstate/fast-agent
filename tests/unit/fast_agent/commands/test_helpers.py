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
    assert "Inspect stored Python helpers" in await command("/commands helpers")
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


async def test_help_and_helpers_both_complete_without_a_second_tab() -> None:
    from fast_agent.ui.prompt.completion_adapter import CompletionAdapter, CompletionQuery

    adapter = CompletionAdapter(agents=["main"])
    for prefix, expected in [("/hel", "/help "), ("/helpe", "/helpers ")]:
        rows, _ = adapter.query(CompletionQuery(prefix))
        assert adapter.apply_candidate(prefix, len(prefix), rows, None)[0] == expected
