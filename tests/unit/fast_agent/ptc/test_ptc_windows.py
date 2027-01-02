"""Native Windows code mode: a virtual Monty cwd, real tools and inert saved values."""

from __future__ import annotations

import os
import shutil
from contextlib import closing
from typing import TYPE_CHECKING

import pytest

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import Settings
from fast_agent.context import Context
from fast_agent.core.logging.logger import get_logger
from fast_agent.mcp.prompt import Prompt
from fast_agent.ptc import PTC_TOOL_NAME
from fast_agent.session import SessionHydrator, SessionManager
from fast_agent.tools.local_filesystem_runtime import LocalFilesystemRuntime
from tests.support.journal import scripted_agent
from tests.unit.fast_agent.ptc.test_ptc_files import _agent, _run, _text, _value_text

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "nt", reason="native Windows code mode"),
]


@pytest.mark.parametrize("override", [None, False, True])
async def test_default_on_and_cli_override_even_on_resume(override: bool | None) -> None:
    context = Context(config=Settings(), ptc_enabled=override)
    agent = McpAgent(AgentConfig("coder", model="generic.test", servers=[]), context=context)
    try:
        for saved in (None, True, False):
            if saved is not None:
                agent.restore_ptc(saved)
            tools = await agent.list_tools()
            expected = override if override is not None else saved is not False
            assert (PTC_TOOL_NAME in {t.name for t in tools.tools}) is expected
    finally:
        await agent.shutdown()


async def test_file_tool_remains_available_without_shell(tmp_path: Path) -> None:
    (tmp_path / "hello.txt").write_text("via-file-tool")
    agent = McpAgent(
        AgentConfig("coder", cwd=tmp_path, servers=[], shell=False),
        context=Context(config=Settings(), ptc_enabled=True),
    )
    agent.set_filesystem_runtime(
        LocalFilesystemRuntime(get_logger(__name__), tmp_path, enable_write=False)
    )
    try:
        await agent.list_tools()
        assert not agent.shell_runtime_enabled
        result = await _run(agent, "await read_text_file(path='hello.txt')")
        assert "via-file-tool" in _value_text(result)
        denied = await _run(agent, "open('hello.txt').read()")
        assert denied.is_error and "PermissionError" in _text(denied)
    finally:
        await agent.shutdown()


async def test_only_tools_see_the_real_workspace(tmp_path: Path) -> None:
    target = tmp_path / "hello.txt"
    target.write_text("via-powershell")
    async with _agent(tmp_path) as (agent, shell):
        assert _value_text(await _run(agent, "import os\nos.getcwd()")) == "/workspace"
        for code in (
            "open('hello.txt').read()",
            f"open({str(target)!r}, 'w').write('changed')",
            "from pathlib import Path\nPath('.').iterdir()",
            "import os\nos.listdir('.')",
        ):
            denied = await _run(agent, code)
            assert denied.is_error and "PermissionError" in _text(denied), _text(denied)
        assert target.read_text() == "via-powershell"
        exe = "pwsh" if shutil.which("pwsh") else "powershell"
        command = f'{exe} -NoProfile -NonInteractive -Command "Get-Content -LiteralPath hello.txt"'
        result = await _run(agent, f"(await {shell}(command={command!r}))['stdout'].strip()")
        assert _value_text(result) == "via-powershell"


async def test_journal_round_trip_values_but_not_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    home = tmp_path / ".fast-agent"
    with closing(SessionManager(cwd=tmp_path, home_override=home)) as manager:
        session = manager.create_session()
        async with scripted_agent() as (writer, _):
            assert (await _run(writer, "@persist\ndef inc(n): return n + 1")).is_error
            assert not (await _run(writer, 'await store("answer", 42)')).is_error
            assert writer.ptc_store is not None and writer.ptc_store.function_state is None
            writer.load_message_history([Prompt.user("saved")])
            await session.save_history(writer)
        await session.close_cleanly()
    with closing(SessionManager(cwd=tmp_path, home_override=home)) as manager:
        reopened = manager.load_session(session.session_id)
        assert reopened is not None
        async with scripted_agent() as (reader, llm):
            await SessionHydrator().hydrate_session(
                session=reopened, agents={"coder": reader}, fallback_agent_name="coder"
            )
            assert llm.calls == 0
            assert _value_text(await _run(reader, 'await load("answer")')) == "42"
