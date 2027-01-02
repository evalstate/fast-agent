from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import pytest_asyncio
from acp.schema import (
    ClientCapabilities,
    FileSystemCapabilities,
    Implementation,
    InitializeResponse,
)
from acp.stdio import spawn_agent_process

from tests.support.acp_helpers import initialize_agent

TEST_DIR = Path(__file__).parent
if str(TEST_DIR) not in sys.path:
    sys.path.append(str(TEST_DIR))

from test_client import TestClient  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator

    import pytest
    from acp.client.connection import ClientSideConnection

CONFIG_PATH = TEST_DIR / "fastagent.config.yaml"


def _fast_agent_cmd(
    name: str,
    *,
    servers: tuple[str, ...] = (),
    home: Path = TEST_DIR / ".fast-agent",
    no_permissions: bool = False,
    shell: bool = False,
    acp_client_tools: bool = False,
) -> tuple[str, ...]:
    cmd = [
        sys.executable,
        "-m",
        "fast_agent.cli",
        "serve",
        "--config-path",
        str(CONFIG_PATH),
        "--transport",
        "acp",
        "--model",
        "passthrough",
        "--name",
        name,
        "--home",
        str(home),
    ]
    if servers:
        cmd.extend(["--servers", *servers])
    if no_permissions:
        cmd.append("--no-permissions")
    if shell:
        cmd.append("--shell")
    if acp_client_tools:
        cmd.append("--acp-client-tools")
    return tuple(cmd)


@asynccontextmanager
async def _spawn_initialized_agent(
    cmd: tuple[str, ...],
    *,
    terminal: bool,
    fs_read: bool = True,
    fs_write: bool = True,
    client_name: str = "pytest-client",
    client_version: str = "0.0.1",
) -> AsyncGenerator[tuple[ClientSideConnection, TestClient, InitializeResponse]]:
    client = TestClient()
    async with spawn_agent_process(lambda _: client, *cmd) as (connection, _process):
        init_response = await initialize_agent(
            connection,
            _process,
            protocol_version=1,
            client_capabilities=ClientCapabilities(
                fs=FileSystemCapabilities(read_text_file=fs_read, write_text_file=fs_write),
                terminal=terminal,
            ),
            client_info=Implementation(name=client_name, version=client_version),
        )
        yield connection, client, init_response


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def acp_basic_process() -> AsyncIterator[
    tuple[ClientSideConnection, TestClient, InitializeResponse]
]:
    cmd = _fast_agent_cmd("fast-agent-acp-test")
    async with _spawn_initialized_agent(cmd, terminal=False) as harness:
        yield harness


@pytest_asyncio.fixture
async def acp_basic(
    acp_basic_process: tuple[ClientSideConnection, TestClient, InitializeResponse],
) -> AsyncIterator[tuple[ClientSideConnection, TestClient, InitializeResponse]]:
    connection, client, init_response = acp_basic_process
    client.reset()
    yield connection, client, init_response


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def acp_content_process() -> AsyncIterator[
    tuple[ClientSideConnection, TestClient, InitializeResponse]
]:
    cmd = _fast_agent_cmd("fast-agent-acp-content-test")
    async with _spawn_initialized_agent(cmd, terminal=False) as harness:
        yield harness


@pytest_asyncio.fixture
async def acp_content(
    acp_content_process: tuple[ClientSideConnection, TestClient, InitializeResponse],
) -> AsyncIterator[tuple[ClientSideConnection, TestClient, InitializeResponse]]:
    connection, client, init_response = acp_content_process
    client.reset()
    yield connection, client, init_response


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def acp_filesystem_toolcall_process() -> AsyncIterator[
    tuple[ClientSideConnection, TestClient, InitializeResponse]
]:
    cmd = _fast_agent_cmd(
        "fast-agent-acp-filesystem-toolcall-test",
        no_permissions=True,
        acp_client_tools=True,
    )
    async with _spawn_initialized_agent(
        cmd,
        terminal=False,
        client_name="pytest-filesystem-client",
    ) as harness:
        yield harness


@pytest_asyncio.fixture
async def acp_filesystem_toolcall(
    acp_filesystem_toolcall_process: tuple[ClientSideConnection, TestClient, InitializeResponse],
) -> AsyncIterator[tuple[ClientSideConnection, TestClient, InitializeResponse]]:
    connection, client, init_response = acp_filesystem_toolcall_process
    client.reset()
    yield connection, client, init_response


@pytest_asyncio.fixture(loop_scope="module")
async def acp_permissions(
    tmp_path: Path,
) -> AsyncIterator[tuple[ClientSideConnection, TestClient, InitializeResponse, Path]]:
    # Persistent decisions apply to all sessions using this home, even with different cwds.
    home = tmp_path / "permissions-home"
    cmd = _fast_agent_cmd("fast-agent-acp-test", servers=("progress_test",), home=home)
    async with _spawn_initialized_agent(cmd, terminal=False) as (connection, client, response):
        yield connection, client, response, home


@pytest_asyncio.fixture(loop_scope="module")
async def acp_session_mcp_isolation(
    tmp_path: Path,
) -> AsyncIterator[tuple[ClientSideConnection, TestClient, InitializeResponse]]:
    cmd = _fast_agent_cmd(
        "fast-agent-acp-mcp-isolation", home=tmp_path / "home", no_permissions=True
    )
    async with _spawn_initialized_agent(cmd, terminal=False) as harness:
        yield harness


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def acp_permissions_no_perms_process() -> AsyncIterator[
    tuple[ClientSideConnection, TestClient, InitializeResponse]
]:
    cmd = _fast_agent_cmd(
        "fast-agent-acp-test",
        servers=("progress_test",),
        no_permissions=True,
    )
    async with _spawn_initialized_agent(cmd, terminal=False) as harness:
        yield harness


@pytest_asyncio.fixture
async def acp_permissions_no_perms(
    acp_permissions_no_perms_process: tuple[ClientSideConnection, TestClient, InitializeResponse],
) -> AsyncIterator[tuple[ClientSideConnection, TestClient, InitializeResponse]]:
    connection, client, init_response = acp_permissions_no_perms_process
    client.reset()
    yield connection, client, init_response


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def acp_runtime_telemetry_shell_process(
    tmp_path_factory: pytest.TempPathFactory,
) -> AsyncIterator[tuple[ClientSideConnection, TestClient, InitializeResponse]]:
    cmd = _fast_agent_cmd(
        "fast-agent-acp-runtime-telemetry-test",
        home=tmp_path_factory.mktemp("acp-telemetry-home"),
        shell=True,
        acp_client_tools=True,
    )
    async with _spawn_initialized_agent(
        cmd,
        terminal=True,
        client_name="pytest-telemetry-client",
    ) as harness:
        yield harness


@pytest_asyncio.fixture
async def acp_runtime_telemetry_shell(
    acp_runtime_telemetry_shell_process: tuple[
        ClientSideConnection, TestClient, InitializeResponse
    ],
) -> AsyncIterator[tuple[ClientSideConnection, TestClient, InitializeResponse]]:
    connection, client, init_response = acp_runtime_telemetry_shell_process
    client.reset()
    yield connection, client, init_response


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def acp_runtime_telemetry_process(
    tmp_path_factory: pytest.TempPathFactory,
) -> AsyncIterator[tuple[ClientSideConnection, TestClient, InitializeResponse]]:
    cmd = _fast_agent_cmd(
        "fast-agent-acp-runtime-telemetry-test",
        home=tmp_path_factory.mktemp("acp-telemetry-home"),
        acp_client_tools=True,
    )
    async with _spawn_initialized_agent(
        cmd,
        terminal=False,
        client_name="pytest-telemetry-client",
    ) as harness:
        yield harness


@pytest_asyncio.fixture
async def acp_runtime_telemetry(
    acp_runtime_telemetry_process: tuple[ClientSideConnection, TestClient, InitializeResponse],
) -> AsyncIterator[tuple[ClientSideConnection, TestClient, InitializeResponse]]:
    connection, client, init_response = acp_runtime_telemetry_process
    client.reset()
    yield connection, client, init_response


@pytest_asyncio.fixture(loop_scope="module")
async def acp_streaming_native_shell(
    tmp_path: Path,
) -> AsyncIterator[tuple[ClientSideConnection, TestClient, InitializeResponse]]:
    # Exercise the provider listener and real tool dispatch without a model API.
    passthrough_with_tool_stream = """
import runpy
from fast_agent.llm.internal.passthrough import PassthroughLLM

generate = PassthroughLLM._apply_prompt_provider_specific

async def stream_tool_call(self, *args, **kwargs):
    response = await generate(self, *args, **kwargs)
    for tool_use_id, request in (response.tool_calls or {}).items():
        event = {"tool_name": request.params.name, "tool_use_id": tool_use_id}
        self._notify_tool_stream_listeners("start", event)
        self._notify_tool_stream_listeners("stop", event)
    return response

PassthroughLLM._apply_prompt_provider_specific = stream_tool_call
runpy.run_module("fast_agent.cli", run_name="__main__")
"""
    cmd = _fast_agent_cmd("fast-agent-native-stream-test", home=tmp_path / "home", shell=True)
    async with _spawn_initialized_agent(
        (cmd[0], "-c", passthrough_with_tool_stream, *cmd[3:]),
        terminal=False,
        fs_read=False,
        fs_write=False,
    ) as harness:
        yield harness


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def acp_tool_notifications_process() -> AsyncIterator[
    tuple[ClientSideConnection, TestClient, InitializeResponse]
]:
    cmd = _fast_agent_cmd(
        "fast-agent-acp-test",
        servers=("progress_test",),
        no_permissions=True,
    )
    async with _spawn_initialized_agent(cmd, terminal=False) as harness:
        yield harness


@pytest_asyncio.fixture
async def acp_tool_notifications(
    acp_tool_notifications_process: tuple[ClientSideConnection, TestClient, InitializeResponse],
) -> AsyncIterator[tuple[ClientSideConnection, TestClient, InitializeResponse]]:
    connection, client, init_response = acp_tool_notifications_process
    client.reset()
    yield connection, client, init_response


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def acp_terminal_shell_process() -> AsyncIterator[
    tuple[ClientSideConnection, TestClient, InitializeResponse]
]:
    cmd = _fast_agent_cmd(
        "fast-agent-acp-terminal-test",
        shell=True,
        acp_client_tools=True,
    )
    async with _spawn_initialized_agent(
        cmd,
        terminal=True,
        client_name="pytest-terminal-client",
    ) as harness:
        yield harness


@pytest_asyncio.fixture
async def acp_terminal_shell(
    acp_terminal_shell_process: tuple[ClientSideConnection, TestClient, InitializeResponse],
) -> AsyncIterator[tuple[ClientSideConnection, TestClient, InitializeResponse]]:
    connection, client, init_response = acp_terminal_shell_process
    client.reset()
    yield connection, client, init_response


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def acp_terminal_no_shell_process() -> AsyncIterator[
    tuple[ClientSideConnection, TestClient, InitializeResponse]
]:
    cmd = _fast_agent_cmd(
        "fast-agent-acp-terminal-test",
        acp_client_tools=True,
    )
    async with _spawn_initialized_agent(
        cmd,
        terminal=True,
        client_name="pytest-terminal-client",
    ) as harness:
        yield harness


@pytest_asyncio.fixture
async def acp_terminal_no_shell(
    acp_terminal_no_shell_process: tuple[ClientSideConnection, TestClient, InitializeResponse],
) -> AsyncIterator[tuple[ClientSideConnection, TestClient, InitializeResponse]]:
    connection, client, init_response = acp_terminal_no_shell_process
    client.reset()
    yield connection, client, init_response


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def acp_terminal_client_unsupported_process() -> AsyncIterator[
    tuple[ClientSideConnection, TestClient, InitializeResponse]
]:
    cmd = _fast_agent_cmd(
        "fast-agent-acp-terminal-test",
        shell=True,
        acp_client_tools=True,
    )
    async with _spawn_initialized_agent(
        cmd,
        terminal=False,
        client_name="pytest-terminal-client",
    ) as harness:
        yield harness


@pytest_asyncio.fixture
async def acp_terminal_client_unsupported(
    acp_terminal_client_unsupported_process: tuple[
        ClientSideConnection, TestClient, InitializeResponse
    ],
) -> AsyncIterator[tuple[ClientSideConnection, TestClient, InitializeResponse]]:
    connection, client, init_response = acp_terminal_client_unsupported_process
    client.reset()
    yield connection, client, init_response
