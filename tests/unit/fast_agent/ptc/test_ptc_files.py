"""Experimental native local filesystem access from Monty."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from mcp_types import CallToolResult, TextContent, Tool

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import ProgrammaticToolCallingSettings, Settings, ShellSettings
from fast_agent.constants import FAST_AGENT_PTC_CALLS
from fast_agent.context import Context
from fast_agent.core.logging.logger import get_logger
from fast_agent.ptc import PTC_TOOL_NAME
from fast_agent.tools.filesystem_tool_definitions import build_read_text_file_tool
from fast_agent.tools.local_shell_executor import LocalEnvironment
from fast_agent.utils.tool_names import is_shell_command_tool_name

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

pytest.importorskip("pydantic_monty")


@asynccontextmanager
async def _agent(
    tmp_path: Path, *, type_check: bool = True, session_cwd: Path | None = None
) -> AsyncGenerator[tuple[McpAgent, str]]:
    """Yield a code-only PTC agent working in ``tmp_path`` and its sandbox shell function."""
    environment = LocalEnvironment(logger=get_logger(__name__), working_directory=tmp_path)
    agent = McpAgent(
        AgentConfig(name="ptc-files", servers=[], shell=True),
        shell_environment=environment,
        context=Context(
            config=Settings(
                ptc=ProgrammaticToolCallingSettings(enabled=True, type_check=type_check),
                shell_execution=ShellSettings(show_bash=False),
            )
        ),
    )
    try:
        if session_cwd is not None:
            agent.bind_session_working_directory(session_cwd)
        await agent.list_tools()
        runtime = agent._ptc.runtime()
        assert runtime is not None
        shell = next(
            name
            for name, function in runtime.functions.items()
            if is_shell_command_tool_name(function.tool_name)
        )
        yield agent, shell
    finally:
        await agent.shutdown()
        await environment.close()


async def _run(agent: McpAgent, code: str) -> CallToolResult:
    return await agent.call_tool(PTC_TOOL_NAME, {"code": code}, "call-1")


def _text(result: CallToolResult) -> str:
    block = result.content[0]
    assert isinstance(block, TextContent)
    return block.text


def _value(result: CallToolResult) -> Any:
    assert not result.is_error, _text(result)
    return json.loads(_text(result).split("Result:\n", 1)[1])


@pytest.mark.asyncio
async def test_python_file_apis_reach_the_tools_working_directory(tmp_path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.c").write_text("int main(){}\n")
    (tmp_path / "blob.bin").write_bytes(bytes([0, 1, 254, 255]))
    code = """
import os
from pathlib import Path
out = {"cwd": os.getcwd(), "listdir": sorted(os.listdir("src"))}
out["checks"] = [os.path.exists("src/main.c"), os.path.isdir("src"), os.path.isfile("nope")]
with open("src/main.c") as f:
    out["read"] = f.read()
with open("notes.txt", "w") as f:
    for i in range(3):
        f.write(f"line {i}\\n")
with open("notes.txt", "a") as f:
    f.write("tail\\n")
out["lines"] = Path("notes.txt").read_text().splitlines()
data = Path("blob.bin").read_bytes()
Path("copy.bin").write_bytes(data + data)
out["sizes"] = [len(data), os.stat("copy.bin").st_size]
os.makedirs("build/obj", exist_ok=True)
out["walk"] = sorted(top for top, _, _ in os.walk("build"))
out["glob"] = sorted(str(p) for p in Path(".").rglob("*.c"))
os.rename("copy.bin", "build/moved.bin")
os.remove("notes.txt")
errors = []
for action in (lambda: open("missing.txt"), lambda: os.mkdir("src"), lambda: os.rmdir("build")):
    try:
        action()
    except OSError as exc:
        errors.append(type(exc).__name__)
out["errors"] = errors
out
"""
    async with _agent(tmp_path) as (agent, _shell):
        value = _value(await _run(agent, code))

    assert value == {
        "cwd": tmp_path.as_posix(),
        "listdir": ["main.c"],
        "checks": [True, True, False],
        "read": "int main(){}\n",
        "lines": ["line 0", "line 1", "line 2", "tail"],
        "sizes": [4, 8],
        "walk": ["build", "build/obj"],
        "glob": ["src/main.c"],
        "errors": ["FileNotFoundError", "FileExistsError", "OSError"],
    }
    assert (tmp_path / "build" / "moved.bin").read_bytes() == bytes([0, 1, 254, 255]) * 2
    assert not (tmp_path / "notes.txt").exists()


@pytest.mark.asyncio
async def test_native_writes_are_visible_to_tools_without_nested_filesystem_calls(tmp_path) -> None:
    async with _agent(tmp_path) as (agent, shell):
        code = (
            "with open('log.txt', 'w') as f:\n"
            "    for i in range(20):\n"
            "        f.write(f'{i}\\n')\n"
            f"r = await {shell}(command='wc -l < log.txt')\n"
            "int(r['stdout'])"
        )
        result = await _run(agent, code)
        tools = [call["tool"] for call in (result.meta or {})[FAST_AGENT_PTC_CALLS]]

    assert _value(result) == 20
    assert len(tools) == 1
    assert is_shell_command_tool_name(tools[0])


@pytest.mark.asyncio
async def test_reads_over_the_size_limit_fail_before_loading_the_file(tmp_path) -> None:
    (tmp_path / "small.bin").write_bytes(b"\x00" * (500 * 1024))
    (tmp_path / "large.iso").write_bytes(b"\x00" * (600 * 1024))
    (tmp_path / "large.txt").write_text("x" * (5 * 1024 * 1024))
    code = """
from pathlib import Path
out = {"small": len(open("small.bin", "rb").read())}
for name, read in (
    ("binary", lambda: open("large.iso", "rb").read(16)),
    ("text", lambda: Path("large.txt").read_text()),
):
    try:
        read()
    except OSError as exc:
        out[name] = [type(exc).__name__, str(exc)]
out
"""
    async with _agent(tmp_path) as (agent, _shell):
        value = _value(await _run(agent, code))

    assert value["small"] == 500 * 1024
    for name, size, limit in (("binary", "600 KB", "512 KB"), ("text", "5 MB", "4 MB")):
        kind, message = value[name]
        assert kind == "OSError"
        assert f"File too large to read in the sandbox ({size}; the limit is {limit}" in message
        assert "head -c" in message


@pytest.mark.asyncio
async def test_rename_follows_rename_semantics(tmp_path) -> None:
    (tmp_path / "empty").mkdir()
    (tmp_path / "target_dir").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "target_dir")
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x").write_text("x")
    (tmp_path / "src").mkdir()
    (tmp_path / "file.txt").write_text("data")
    os.link(tmp_path / "file.txt", tmp_path / "hardlink.txt")
    (tmp_path / "alias").symlink_to(tmp_path / "file.txt")
    code = """
import os
os.rename("empty", "empty")
os.rename("alias", os.path.abspath("alias"))
os.rename("file.txt", "hardlink.txt")
os.rename("hardlink.txt", "link")
errors = []
for source, target in (("src", "full"), ("src", "link"), ("empty", "file.txt")):
    try:
        os.rename(source, target)
    except OSError as exc:
        errors.append(str(exc))
os.rename("src", "empty")
errors
"""
    async with _agent(tmp_path) as (agent, _shell):
        errors = _value(await _run(agent, code))

    assert (tmp_path / "file.txt").read_text() == "data"
    assert (tmp_path / "alias").is_symlink()
    assert not (tmp_path / "link").is_symlink() and (tmp_path / "link").read_text() == "data"
    assert list((tmp_path / "target_dir").iterdir()) == []
    assert (tmp_path / "empty").is_dir() and not (tmp_path / "src").exists()
    assert ["Directory not empty" in errors[0], "Not a directory" in errors[1]] == [True, True]
    assert "Not a directory" in errors[2]


class _RecordingFilesystem:
    """An injected filesystem runtime (as ACP provides) for an agent without a shell."""

    def __init__(self) -> None:
        self.reads: list[str] = []

    @property
    def tools(self) -> list[Tool]:
        return [build_read_text_file_tool()]

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        tool_use_id: str | None = None,
        *,
        request_params: Any = None,
    ) -> CallToolResult:
        self.reads.append(str((arguments or {})["path"]))
        return CallToolResult(content=[TextContent(type="text", text="notes")])

    def metadata(self) -> dict[str, Any]:
        return {}


@pytest.mark.asyncio
async def test_relative_paths_resolve_against_the_agent_directory_without_a_shell(
    tmp_path,
) -> None:
    from fast_agent.tools.local_filesystem_runtime import LocalFilesystemRuntime

    (tmp_path / "notes.txt").write_text("notes")
    filesystem = LocalFilesystemRuntime(get_logger(__name__), tmp_path, enable_write=False)
    agent = McpAgent(
        AgentConfig(name="ptc-no-shell", servers=[], cwd=tmp_path),
        context=Context(config=Settings(ptc=ProgrammaticToolCallingSettings(enabled=True))),
    )
    agent.set_filesystem_runtime(filesystem)
    try:
        await agent.list_tools()
        result = await _run(agent, "from pathlib import Path\nPath('notes.txt').read_text()")
        denied = await _run(agent, "from pathlib import Path\nPath('out.txt').write_text('no')")
    finally:
        await agent.shutdown()

    assert _value_text(result) == "notes"
    assert denied.is_error and "PermissionError" in _text(denied)
    assert not (tmp_path / "out.txt").exists()


def _value_text(result: CallToolResult) -> str:
    assert not result.is_error, _text(result)
    return _text(result).split("Result:\n", 1)[1]


@pytest.mark.asyncio
@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="needs POSIX permissions")
async def test_a_failed_rename_keeps_the_target_it_would_replace(tmp_path) -> None:
    (tmp_path / "locked").mkdir()
    (tmp_path / "locked" / "source").write_text("source")
    (tmp_path / "locked" / "source_dir").mkdir()
    (tmp_path / "target_file").write_text("target")
    (tmp_path / "link").symlink_to(tmp_path / "target_file")
    (tmp_path / "empty").mkdir()
    (tmp_path / "locked").chmod(0o555)
    code = """
import os
errors = []
for source, target in (("locked/source", "link"), ("locked/source_dir", "empty")):
    try:
        os.rename(source, target)
    except OSError as exc:
        errors.append(type(exc).__name__)
errors
"""
    try:
        async with _agent(tmp_path) as (agent, _shell):
            errors = _value(await _run(agent, code))
    finally:
        (tmp_path / "locked").chmod(0o755)

    assert errors == ["PermissionError", "PermissionError"]
    assert (tmp_path / "link").is_symlink() and (tmp_path / "link").read_text() == "target"
    assert (tmp_path / "empty").is_dir()
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "empty",
        "link",
        "locked",
        "target_file",
    ]


@pytest.mark.asyncio
async def test_reads_after_a_change_see_the_new_contents(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("old a")
    (tmp_path / "b.txt").write_text("old b")
    (tmp_path / "c.txt").write_text("c")
    code = """
import os
from pathlib import Path
fa = open("a.txt")
Path("a.txt").write_text("new a")
fb = open("b.txt")
os.rename("c.txt", "b.txt")
[fa.read(), fb.read()]
"""
    async with _agent(tmp_path) as (agent, _shell):
        assert _value(await _run(agent, code)) == ["new a", "c"]


@pytest.mark.asyncio
async def test_a_relative_agent_directory_resolves_for_the_sandbox(tmp_path, monkeypatch) -> None:
    (tmp_path / "work").mkdir()
    monkeypatch.chdir(tmp_path)
    agent = McpAgent(
        AgentConfig(name="ptc-relative", servers=[], shell=True, cwd=Path("work")),
        context=Context(
            config=Settings(
                ptc=ProgrammaticToolCallingSettings(enabled=True),
                shell_execution=ShellSettings(show_bash=False),
            )
        ),
    )
    try:
        await agent.list_tools()
        runtime = agent._ptc.runtime()
        assert runtime is not None
        shell = next(
            name
            for name, function in runtime.functions.items()
            if is_shell_command_tool_name(function.tool_name)
        )
        written = await _run(
            agent,
            "open('out.txt', 'w').write('hi')\nimport os\n"
            f"[os.getcwd(), (await {shell}(command='pwd'))['stdout'].strip()]",
        )
    finally:
        await agent.shutdown()

    work = (tmp_path / "work").resolve().as_posix()
    assert _value(written) == [work, work]
    assert (tmp_path / "work" / "out.txt").read_text() == "hi"


@pytest.mark.asyncio
async def test_acp_binding_reaches_ptc_file_apis_and_shell(tmp_path: Path) -> None:
    session = tmp_path / "session"
    session.mkdir()
    async with _agent(tmp_path, session_cwd=session) as (agent, shell):
        result = await _run(
            agent,
            "open('out.txt', 'w').write('session')\nimport os\n"
            f"[os.getcwd(), (await {shell}(command='pwd'))['stdout'].strip()]",
        )
    assert _value(result) == [session.as_posix(), session.as_posix()]
    assert (session / "out.txt").read_text() == "session"
    assert not (tmp_path / "out.txt").exists()


@pytest.mark.asyncio
async def test_odd_entries_list_and_stat_like_python(tmp_path) -> None:
    (tmp_path / "dangling").symlink_to(tmp_path / "missing")
    (tmp_path / "names").mkdir()
    (tmp_path / "names" / "one\ntwo").write_text("x")
    (tmp_path / "names" / "two").write_text("y")
    code = """
import os
from pathlib import Path
try:
    os.stat("dangling")
    stat = "no error"
except OSError as exc:
    stat = type(exc).__name__
[
    stat,
    sorted(os.listdir("names")),
    sorted(p.name for p in Path("names").glob("*")),
    sorted(f for _, _, files in os.walk("names") for f in files),
]
"""
    async with _agent(tmp_path) as (agent, _shell):
        stat, *listings = _value(await _run(agent, code))

    assert stat == "FileNotFoundError"
    assert listings == [["one\ntwo", "two"]] * 3


@pytest.mark.asyncio
async def test_writes_made_before_a_script_error_are_kept(tmp_path) -> None:
    async with _agent(tmp_path) as (agent, _shell):
        result = await _run(agent, "open('partial.txt', 'w').write('done')\n1 / 0")

    assert result.is_error
    assert "ZeroDivisionError" in _text(result)
    assert (tmp_path / "partial.txt").read_text() == "done"


@pytest.mark.asyncio
@pytest.mark.parametrize("shell", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
async def test_custom_and_mixed_filesystems_require_an_adapter(tmp_path, shell, enabled) -> None:
    from fast_agent.core.exceptions import AgentConfigError

    filesystem = _RecordingFilesystem()
    agent = McpAgent(
        AgentConfig(name="ptc-custom", servers=[], shell=shell, cwd=tmp_path),
        context=Context(config=Settings(ptc=ProgrammaticToolCallingSettings(enabled=enabled))),
    )
    try:
        if enabled:
            # Binding the environment is a session start: an explicit PTC fails there.
            with pytest.raises(AgentConfigError, match="local POSIX"):
                agent.set_filesystem_runtime(filesystem)
            with pytest.raises(AgentConfigError, match="local POSIX"):
                await agent.list_tools()
            with pytest.raises(AgentConfigError, match="local POSIX"):
                await _run(agent, "open('out.txt', 'w').write('wrong workspace')")
        else:
            agent.set_filesystem_runtime(filesystem)
            tools = await agent.list_tools()
            assert PTC_TOOL_NAME not in {tool.name for tool in tools.tools}
            assert not (await agent.call_tool("read_text_file", {"path": "notes.txt"})).is_error
            assert filesystem.reads == ["notes.txt"]
    finally:
        await agent.shutdown()
    assert not (tmp_path / "out.txt").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["docker", "custom-local"])
async def test_nonlocal_and_unknown_environments_are_rejected(tmp_path, kind) -> None:
    from fast_agent.core.exceptions import AgentConfigError
    from fast_agent.tools.docker_shell_environment import DockerShellEnvironment

    class CustomEnvironment(LocalEnvironment):
        pass

    environment = (
        DockerShellEnvironment(container="unused")
        if kind == "docker"
        else CustomEnvironment(logger=get_logger(__name__), working_directory=tmp_path)
    )
    try:
        with pytest.raises(AgentConfigError, match="local POSIX"):
            McpAgent(
                AgentConfig(name="ptc-environment", servers=[], shell=True),
                shell_environment=environment,
                context=Context(config=Settings(ptc=ProgrammaticToolCallingSettings(enabled=True))),
            )
    finally:
        await environment.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("context_only", [False, True])
async def test_acp_terminal_requires_an_adapter(context_only: bool) -> None:
    from unittest.mock import Mock

    from acp import AgentSideConnection

    from fast_agent.acp.acp_context import ACPContext
    from fast_agent.acp.terminal_runtime import ACPTerminalRuntime
    from fast_agent.core.exceptions import AgentConfigError

    connection = Mock(spec=AgentSideConnection)
    acp = ACPContext(connection=connection, session_id="ptc")
    terminal = ACPTerminalRuntime(connection, "ptc", "test")
    agent = McpAgent(
        AgentConfig(name="ptc-acp", servers=[]),
        context=Context(
            config=Settings(ptc=ProgrammaticToolCallingSettings(enabled=True)), acp=acp
        ),
    )
    try:
        if context_only:
            # The terminal serves other agents; this one keeps the local environment.
            acp.set_terminal_runtime(terminal)
            tools = await agent.list_tools()
            assert PTC_TOOL_NAME in {tool.name for tool in tools.tools}
        else:
            with pytest.raises(AgentConfigError, match="local POSIX"):
                agent.set_external_runtime(terminal)
    finally:
        await agent.shutdown()


async def _no_dispatch(_name, _arguments, _call_id) -> CallToolResult:
    pytest.fail("Native file access must not dispatch MCP tools")


@pytest.mark.asyncio
async def test_named_mcp_tools_do_not_grant_host_filesystem_access(tmp_path) -> None:
    from fast_agent.ptc.runtime import ProgrammaticToolRuntime

    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(enabled=True))
    runtime.model_tools(
        [
            build_read_text_file_tool(),
            Tool(name="remote__execute", input_schema={"type": "object"}),
        ]
    )
    (tmp_path / "secret").write_text("not available")

    try:
        result = await runtime.execute(
            {"code": "open('secret').read()"}, _no_dispatch, cwd=tmp_path.as_posix()
        )
    finally:
        await runtime.close()
    assert result.is_error and "PermissionError" in _text(result)
    assert "not available" not in _text(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("type_check", [True, False])
@pytest.mark.parametrize("read", [True, False])
@pytest.mark.parametrize("write", [True, False])
@pytest.mark.parametrize("path", ["../shared", "link"])
async def test_native_file_permissions_across_parent_and_symlink_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    type_check: bool,
    read: bool,
    write: bool,
    path: str,
) -> None:
    from fast_agent.ptc.runtime import ProgrammaticToolRuntime

    # The working directory resolves relative names; it is not a filesystem jail.
    host = tmp_path / "host"
    host.mkdir()
    monkeypatch.chdir(host)
    monkeypatch.setenv("HOME", host.as_posix())
    work = tmp_path / "work"
    work.mkdir()
    shared = tmp_path / "shared"
    shared.mkdir()
    if path == "link":
        (work / "link").symlink_to(shared, target_is_directory=True)
    source = shared / "input"
    source.write_text("original")
    code = f"""
base = {path!r}
def attempt(action):
    try:
        return action()
    except PermissionError:
        return "denied"

reads = [
    attempt(lambda: pathlib.Path(base, "input").read_text()),
    attempt(lambda: open(base + "/input").read()),
    [name for _, _, files in os.walk(base) for name in files],
    attempt(lambda: [entry.name for entry in os.scandir(base)]),
]
writes = [
    attempt(lambda: open(base + "/input", "w").write("new")),
    attempt(lambda: pathlib.Path(base, "output").write_text("copy")),
]
[os.getenv("HOME"), reads, writes]
"""
    runtime = ProgrammaticToolRuntime(
        ProgrammaticToolCallingSettings(enabled=True, type_check=type_check)
    )
    runtime.model_tools([], file_read=read, file_write=write)

    try:
        result = await runtime.execute({"code": code}, _no_dispatch, cwd=work.as_posix())
    finally:
        await runtime.close()

    home, reads, writes = _value(result)
    assert home == (Path.home().as_posix() if read else None)
    if read:
        assert reads == ["original", "original", ["input"], ["input"]]
    else:
        # os.walk ignores directory access errors by default.
        assert reads == ["denied", "denied", [], "denied"]
    assert writes == ([3, 4] if write else ["denied", "denied"])
    assert source.read_text() == ("new" if write else "original")
    output = shared / "output"
    if write:
        assert output.read_text() == "copy"
    else:
        assert not output.exists()


def test_filesystem_leaves_unrelated_os_callbacks_to_monty() -> None:
    from pydantic_monty import NOT_HANDLED

    from fast_agent.ptc.files import SandboxFilesystem

    files = SandboxFilesystem(read=True, write=True)
    assert files(name="os.urandom", args=(1,), kwargs={}, is_async=True) is NOT_HANDLED


@pytest.mark.asyncio
async def test_open_does_not_read_or_keep_file_descriptors(tmp_path, monkeypatch) -> None:
    import fast_agent.ptc.files as files

    path = tmp_path / "data.txt"
    path.write_text("old")
    descriptors: list[int] = []
    native_open = files.os.open

    def record_open(*args, **kwargs):
        fd = native_open(*args, **kwargs)
        descriptors.append(fd)
        return fd

    def unexpected_read(*args):
        pytest.fail("open must not read file contents")

    monkeypatch.setattr(files.os, "open", record_open)
    monkeypatch.setattr(files, "_read", unexpected_read)
    adapter = files.SandboxFilesystem(read=True, write=True)
    for _ in range(20):
        await adapter(name="open", args=(path, "r"), kwargs={}, is_async=True)
    for descriptor in descriptors:
        with pytest.raises(OSError):
            os.fstat(descriptor)


@pytest.mark.asyncio
async def test_cancellation_settles_a_started_native_write(tmp_path, monkeypatch) -> None:
    import asyncio
    import threading

    from fast_agent.ptc.files import SandboxFilesystem

    started = threading.Event()
    release = threading.Event()
    native_write = SandboxFilesystem.path_write_text

    def slow_write(self, path, data):
        started.set()
        assert release.wait(timeout=5)
        return native_write(self, path, data)

    monkeypatch.setattr(SandboxFilesystem, "path_write_text", slow_write)
    async with _agent(tmp_path) as (agent, _shell):
        task = asyncio.create_task(
            _run(agent, "from pathlib import Path\nPath('out').write_text('ok')")
        )
        try:
            assert await asyncio.to_thread(started.wait, 5)
            task.cancel()
            await asyncio.sleep(0.01)
            assert not task.done()
        finally:
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert (tmp_path / "out").read_text() == "ok"


@pytest.mark.asyncio
async def test_native_errors_and_text_semantics(tmp_path) -> None:
    (tmp_path / "text").write_bytes("café\r\nline\rend".encode())
    (tmp_path / "directory").mkdir()
    os.mkfifo(tmp_path / "fifo")
    code = """
from pathlib import Path
errors = []
for action in (
    lambda: open('directory'),
    lambda: open('fifo'),
    lambda: Path('missing/child').write_text('no'),
):
    try:
        action()
    except OSError as exc:
        errors.append(type(exc).__name__)
[Path('text').read_text(), errors]
"""
    async with _agent(tmp_path) as (agent, _shell):
        assert _value(await _run(agent, code)) == [
            "café\nline\nend",
            ["IsADirectoryError", "OSError", "FileNotFoundError"],
        ]
    assert not (tmp_path / "missing").exists()


@pytest.mark.asyncio
async def test_environment_changes_cannot_reuse_a_local_ptc_runtime(tmp_path) -> None:
    from fast_agent.core.exceptions import AgentConfigError

    settings = Settings(ptc=ProgrammaticToolCallingSettings(enabled=True))
    agent = McpAgent(
        AgentConfig(name="ptc-switch", servers=[], shell=True, cwd=tmp_path),
        context=Context(config=settings),
    )
    try:
        await agent.list_tools()
        with pytest.raises(AgentConfigError, match="local POSIX"):
            agent.set_filesystem_runtime(_RecordingFilesystem())
        with pytest.raises(AgentConfigError, match="local POSIX"):
            await _run(agent, "open('wrong', 'w').write('no')")
        settings.ptc.enabled = False
        tools = await agent.list_tools()
        assert PTC_TOOL_NAME not in {tool.name for tool in tools.tools}
    finally:
        await agent.shutdown()
    assert not (tmp_path / "wrong").exists()


@pytest.mark.asyncio
async def test_local_environment_filesystem_cwd_without_a_shell(tmp_path) -> None:
    from fast_agent.tools.environment_filesystem_runtime import EnvironmentFilesystemRuntime

    (tmp_path / "notes").write_text("local environment")
    environment = LocalEnvironment(logger=get_logger(__name__), working_directory=tmp_path)
    agent = McpAgent(
        AgentConfig(name="ptc-local-files", servers=[]),
        shell_environment=environment,
        context=Context(config=Settings(ptc=ProgrammaticToolCallingSettings(enabled=True))),
    )
    agent.set_filesystem_runtime(EnvironmentFilesystemRuntime(environment, enable_write=False))
    try:
        await agent.list_tools()
        assert _value_text(await _run(agent, "open('notes').read()")) == "local environment"
        assert _value(await _run(agent, "dict(os.environ)")) == {"HOME": Path.home().as_posix()}
    finally:
        await agent.shutdown()
        await environment.close()


@pytest.mark.asyncio
async def test_positional_write_and_update_mode_enforce_read_and_write_permissions(
    tmp_path,
) -> None:
    from pathlib import PurePosixPath

    from fast_agent.ptc.files import SandboxFilesystem

    target = tmp_path / "data.bin"
    target.write_bytes(b"hello world")

    read_only = SandboxFilesystem(read=True, write=False)
    with pytest.raises(PermissionError, match="writing is not enabled"):
        await read_only(
            name="Path.write_bytes_at",
            args=(PurePosixPath(target.as_posix()), 0, b"HELLO"),
            kwargs={},
            is_async=True,
        )
    with pytest.raises(PermissionError, match="writing is not enabled"):
        await read_only(
            name="open",
            args=(PurePosixPath(target.as_posix()), "w+b"),
            kwargs={},
            is_async=True,
        )
    assert target.read_bytes() == b"hello world"

    write_only = SandboxFilesystem(read=False, write=True)
    with pytest.raises(PermissionError, match="reading is not enabled"):
        await write_only(
            name="Path.read_bytes",
            args=(PurePosixPath(target.as_posix()),),
            kwargs={},
            is_async=True,
        )
    assert target.read_bytes() == b"hello world"


@pytest.mark.asyncio
async def test_binary_chunked_write_past_read_limit_and_positional_overwrite(tmp_path) -> None:
    from pathlib import PurePosixPath

    from pydantic_monty import AsyncMonty

    from fast_agent.ptc.files import MAX_BINARY_READ_BYTES, SandboxFilesystem

    chunk = b"x" * (MAX_BINARY_READ_BYTES // 2 + 1024)
    big = tmp_path / "big.bin"
    write_only = SandboxFilesystem(read=False, write=True)
    read_write = SandboxFilesystem(read=True, write=True)

    async with AsyncMonty(min_processes=1, max_processes=1) as pool:
        async with pool.checkout(script_name="wb_chunked.py") as session:
            await session.feed_run(
                f"with open({big.as_posix()!r}, 'wb') as f:\n"
                f"    f.write(b'x' * {len(chunk)})\n"
                f"    f.write(b'y' * {len(chunk)})\n"
                f"    f.write(b'tail')\n",
                os=write_only,
            )
        assert big.read_bytes() == chunk + (b"y" * len(chunk)) + b"tail"

        overwrite = tmp_path / "overwrite.bin"
        async with pool.checkout(script_name="wb_seek.py") as session:
            data = await session.feed_run(
                f"with open({overwrite.as_posix()!r}, 'w+b') as f:\n"
                "    f.write(b'hello world!')\n"
                "    f.seek(6)\n"
                "    f.write(b'monty')\n"
                "    f.seek(0)\n"
                "    out = f.read()\n"
                "out\n",
                os=read_write,
            )
        assert data == b"hello monty!"
        assert overwrite.read_bytes() == b"hello monty!"

        with pytest.raises(ValueError, match="past the end"):
            read_write.path_write_bytes_at(PurePosixPath(overwrite.as_posix()), 100, b"z")


@pytest.mark.asyncio
async def test_sorted_pathlib_paths_matches_cpython_ordering(tmp_path: Path) -> None:
    from pathlib import PurePosixPath

    paths = ["a/b", "/a", "a", "a-b", ".", "/", "a.txt", "../b"]
    (tmp_path / "b.txt").write_text("b", encoding="utf-8")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "a-b").mkdir()
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "b").write_text("nested", encoding="utf-8")

    async with _agent(tmp_path) as (agent, _):
        result = await _run(
            agent,
            "import json\n"
            "root = pathlib.Path('.')\n"
            f"paths = [pathlib.Path(s) for s in {paths!r}]\n"
            "iterdir_names = [p.name for p in sorted(root.iterdir())]\n"
            "glob_names = [p.name for p in sorted(root.glob('*.txt'))]\n"
            "set_names = [p.name for p in sorted(set(root.glob('*.txt')), reverse=True)]\n"
            "part_order = [str(p) for p in sorted([pathlib.Path('a-b'), pathlib.Path('a/b')])]\n"
            "key_order = [str(p) for p in sorted([pathlib.Path('a-b'), pathlib.Path('a/b')], key=str)]\n"
            "print(json.dumps({\n"
            "    'iterdir': iterdir_names,\n"
            "    'glob': glob_names,\n"
            "    'set_rev': set_names,\n"
            "    'paths': [str(p) for p in sorted(paths)],\n"
            "    'parts': part_order,\n"
            "    'str': key_order,\n"
            "}))\n",
        )
        assert not result.is_error, _text(result)
        payload = json.loads(_text(result).split("Output:\n", 1)[1])
        assert payload["iterdir"] == ["a", "a-b", "a.txt", "b.txt"]
        assert payload["glob"] == ["a.txt", "b.txt"]
        assert payload["set_rev"] == ["b.txt", "a.txt"]
        assert payload["paths"] == [str(p) for p in sorted(map(PurePosixPath, paths))]
        assert payload["parts"] == ["a/b", "a-b"]
        assert payload["str"] == ["a-b", "a/b"]

        mixed = await _run(agent, "sorted([pathlib.Path('a'), 'b'])")
        assert mixed.is_error
        assert "TypeError" in _text(mixed)


@pytest.mark.asyncio
async def test_path_resolve_and_absolute_return_path_objects(tmp_path: Path) -> None:
    (tmp_path / "hello.txt").write_text("hi", encoding="utf-8")

    async with _agent(tmp_path) as (agent, _):
        result = await _run(
            agent,
            "r = pathlib.Path('hello.txt').resolve()\n"
            "a = pathlib.Path('hello.txt').absolute()\n"
            "print(json.dumps({\n"
            "    'r_type': type(r).__name__,\n"
            "    'r_exists': r.exists(),\n"
            "    'a_type': type(a).__name__,\n"
            "    'a_exists': a.exists(),\n"
            "}))\n",
        )
        assert not result.is_error, _text(result)
        payload = json.loads(_text(result).split("Output:\n", 1)[1])
        assert payload == {
            "r_type": "PosixPath",
            "r_exists": True,
            "a_type": "PosixPath",
            "a_exists": True,
        }


@pytest.mark.asyncio
async def test_expanduser_works_without_exposing_other_env_vars(tmp_path: Path) -> None:
    expected_home = Path.home().as_posix()

    async with _agent(tmp_path) as (agent, _):
        path = "path = pathlib.Path('~/.fast-agent')\n"
        failed = await _run(agent, path + "path.expanduser()")
        assert failed.is_error and "os.path.expanduser(str(path))" in _text(failed)
        expanded = await _run(agent, path + "str(pathlib.Path(os.path.expanduser(str(path))))")
        assert not expanded.is_error, _text(expanded)
        assert _value_text(expanded) == f"{expected_home}/.fast-agent"

        assert _value_text(await _run(agent, "os.getenv('PATH', 'missing')")) == "missing"


@pytest.mark.asyncio
@pytest.mark.parametrize("type_check", [True, False])
async def test_shell_environment_is_allowlisted_and_refreshed_per_run(
    tmp_path, monkeypatch, type_check: bool
) -> None:
    monkeypatch.setenv("HC_TERMINAL_ID", "t25k")
    monkeypatch.setenv("HC_TERMINAL_SOCKET", "/run/example.sock")
    monkeypatch.setenv("EXAMPLE_API_KEY", "secret")
    monkeypatch.setenv("BUILD_ID", "first")
    monkeypatch.setenv("USER", "demo")
    async with _agent(tmp_path, type_check=type_check) as (agent, _):
        assert agent.context is not None
        settings = agent.context.config
        assert settings is not None
        settings._fast_agent_home = tmp_path
        settings.ptc.inherit_env = ["BUILD_ID", "EXAMPLE_*"]
        result = await _run(
            agent,
            """[dict(os.environ), os.getenv("HC_TERMINAL_ID"), os.getenv("EXAMPLE_API_KEY")]""",
        )
        env, terminal, secret = _value(result)
        assert env["HC_TERMINAL_ID"] == terminal == "t25k"
        assert env["HOME"] == Path.home().as_posix()
        assert env["USER"] == "demo"
        assert env["FAST_AGENT_RUNTIME_HOME"] == str(tmp_path)
        assert env["BUILD_ID"] == "first"
        assert secret is None
        assert not {"EXAMPLE_API_KEY", "PATH", "HC_TERMINAL_SOCKET"} & env.keys()

        monkeypatch.delenv("HC_TERMINAL_SOCKET")
        monkeypatch.setenv("BUILD_ID", "second")
        settings._fast_agent_no_home = True
        second = _value(await _run(agent, "dict(os.environ)"))
        assert second["BUILD_ID"] == "second"
        assert "FAST_AGENT_RUNTIME_HOME" not in second
        assert "HC_TERMINAL_ID" not in second


@pytest.mark.asyncio
@pytest.mark.parametrize("type_check", [True, False])
async def test_next_consumes_generators_lazily(tmp_path: Path, type_check: bool) -> None:
    async with _agent(tmp_path, type_check=type_check) as (agent, _):
        result = await _run(
            agent,
            """
seen = []
def visit(x):
    seen.append(x)
    return x

items = (visit(x) for x in [1, 2, 3] if x > 1)
before = len(seen)
first = next(items)
after = len(seen)
second = next(items, "none")
fallback = next(items, "none")
print(json.dumps([before, first, after, second, fallback, seen, next(iter(["a", "b"]))]))
""",
        )
        assert not result.is_error, _text(result)
        payload = json.loads(_text(result).split("Output:\n", 1)[1])
        assert payload == [0, 2, 1, 3, "none", [2, 3], "a"]

        empty = await _run(agent, "next(x for x in [] if x)")
        assert empty.is_error
        assert "StopIteration" in _text(empty)

        not_iterator = await _run(agent, "next([1, 2])")
        assert not_iterator.is_error
        expected = "invalid-argument-type" if type_check else "TypeError"
        assert expected in _text(not_iterator)


@pytest.mark.asyncio
@pytest.mark.parametrize("type_check", [True, False])
async def test_generator_file_access_suggests_a_loop(tmp_path: Path, type_check: bool) -> None:
    (tmp_path / "a").write_text("yes")
    async with _agent(tmp_path, type_check=type_check) as (agent, _):
        paths = "paths = [pathlib.Path('a'), pathlib.Path('missing')]\n"
        failed = await _run(agent, paths + "any(p.read_text() for p in paths)")
        assert failed.is_error
        assert "`for` loop" in _text(failed)
        assert "gather" not in _text(failed)

        gen = "def gen():\n    for p in paths:\n        yield p.read_text()\n"
        failed = await _run(agent, paths + gen + "any(gen())")
        assert failed.is_error and "`for` loop" in _text(failed)

        fixed = await _run(agent, paths + "for p in paths:\n    if p.read_text():\n        break")
        assert not fixed.is_error, _text(fixed)


@pytest.mark.asyncio
async def test_file_iterator_recovery_without_replaying_effects(tmp_path: Path) -> None:
    (tmp_path / "records").write_text("one\ntwo\n")
    async with _agent(tmp_path) as (agent, _):
        tools = (await agent.list_tools()).tools
        sandbox = next(t for t in tools if t.name == PTC_TOOL_NAME)
        assert "generator expressions" in (sandbox.description or "")
        failed = await _run(
            agent,
            "open('log', 'a').write('started\\n')\nsum(1 for line in open('records'))",
        )
        assert failed.is_error
        assert "`for` loop" in _text(failed)
        assert "earlier side effects" in _text(failed)
        assert "f.readlines()" in _text(failed)
        fixed = await _run(agent, "with open('records') as f:\n    n = len(f.readlines())\nn")
        assert _value(fixed) == 2
        numbered = await _run(
            agent,
            "with open('records') as f:\n"
            "    rows = [str(i) + row.strip() for i, row in enumerate(f.readlines())]\nrows",
        )
        assert _value(numbered) == ["0one", "1two"]
        assert (tmp_path / "log").read_text() == "started\n"


@pytest.mark.asyncio
async def test_targeted_monty_gap_hints(tmp_path: Path) -> None:
    async with _agent(tmp_path) as (agent, _):
        home_err = await _run(agent, "pathlib.Path.home()")
        assert home_err.is_error
        assert "os.path.expanduser" in _text(home_err)

        glob_err = await _run(agent, "import glob\nglob.glob('*.py')")
        assert glob_err.is_error
        assert "Path.glob" in _text(glob_err)

        excl_err = await _run(agent, "open('exclusive.txt', 'x')")
        assert excl_err.is_error
        assert "await edit_file(path=path, new_string=content)" in _text(excl_err)
        assert "os.path.exists" not in _text(excl_err)


@pytest.mark.asyncio
async def test_slice_file_helper_reads_ranges_paths_and_non_utf8(tmp_path: Path) -> None:
    (tmp_path / "sample.py").write_text("alpha\nbeta\ngamma\ndelta\n", encoding="utf-8")
    (tmp_path / "empty.txt").write_text("", encoding="utf-8")
    (tmp_path / "latin.txt").write_bytes(b"ok\n\xff\xfebad\n")

    async with _agent(tmp_path) as (agent, _):
        tools = (await agent.list_tools()).tools
        code_tool = next(tool for tool in tools if tool.name == PTC_TOOL_NAME)
        assert code_tool.description is not None
        assert "slice_file(path, start=1, end=None)" in code_tool.description

        result = await _run(
            agent,
            "import json\n"
            "print(json.dumps({\n"
            "    'mid': slice_file('sample.py', 2, 3),\n"
            "    'path_all': slice_file(pathlib.Path('sample.py')),\n"
            "    'clamped': slice_file('sample.py', 3, 99),\n"
            "    'empty': slice_file('empty.txt'),\n"
            "    'past_eof': slice_file('sample.py', 10, 20),\n"
            "    'non_utf8': slice_file('latin.txt', 1, 2),\n"
            "}))\n",
        )
        assert not result.is_error, _text(result)
        payload = json.loads(_text(result).split("Output:\n", 1)[1])
        assert payload["mid"] == "=== sample.py:2-3 (of 4) ===\n   2: beta\n   3: gamma"
        assert payload["path_all"] == (
            "=== sample.py:1-4 (of 4) ===\n   1: alpha\n   2: beta\n   3: gamma\n   4: delta"
        )
        assert payload["clamped"] == "=== sample.py:3-4 (of 4) ===\n   3: gamma\n   4: delta"
        assert payload["empty"] == "=== empty.txt (empty) ==="
        assert payload["past_eof"] == "=== sample.py:10-4 (of 4 lines) ==="
        assert (
            payload["non_utf8"] == "=== latin.txt:1-2 (of 2) ===\n   1: ok\n   2: \ufffd\ufffdbad"
        )


@pytest.mark.asyncio
async def test_slice_file_absent_without_file_read() -> None:
    agent = McpAgent(
        AgentConfig(name="ptc-no-files", servers=[], shell=False),
        context=Context(
            config=Settings(ptc=ProgrammaticToolCallingSettings(enabled=True)),
        ),
    )
    try:
        tools = (await agent.list_tools()).tools
        code_tool = next(tool for tool in tools if tool.name == PTC_TOOL_NAME)
        assert code_tool.description is not None
        assert "slice_file" not in code_tool.description
        assert "generator expressions" not in code_tool.description

        assert _value(await _run(agent, "dict(os.environ)")) == {}
        result = await _run(agent, "slice_file('sample.py')")
        assert result.is_error
        assert "slice_file" in _text(result)
    finally:
        await agent.shutdown()
