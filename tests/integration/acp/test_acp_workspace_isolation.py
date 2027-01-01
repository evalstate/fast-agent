from __future__ import annotations

import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest
from acp.connection import StreamDirection
from acp.schema import (
    AllowedOutcome,
    ClientCapabilities,
    FileSystemCapabilities,
    PermissionOption,
    RequestPermissionResponse,
    TextContentBlock,
    ToolCallUpdate,
)
from acp.stdio import spawn_agent_process
from test_client import TestClient

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

    from acp.client.connection import ClientSideConnection
    from acp.connection import StreamEvent
    from acp.schema import PromptResponse

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


class WorkspaceClient(TestClient):
    def __init__(self) -> None:
        super().__init__()
        self.inbound: list[dict[str, Any]] = []
        self.decisions: dict[str, str] = {}
        self.blocked_session: str | None = None
        self.permission_pending = asyncio.Event()

    def observe(self, event: StreamEvent) -> None:
        # Record on receipt, not in scheduled notification callbacks, so the
        # RPC result is a deterministic boundary for assertions about updates.
        if event.direction == StreamDirection.INCOMING:
            self.inbound.append(event.message)

    def params(self, method: str) -> list[dict[str, Any]]:
        return [message["params"] for message in self.inbound if message.get("method") == method]

    async def request_permission(
        self,
        session_id: str,
        tool_call: ToolCallUpdate,
        options: list[PermissionOption],
        **kwargs: Any,
    ) -> RequestPermissionResponse:
        if session_id == self.blocked_session:
            self.permission_pending.set()
            await asyncio.Future()  # Do not grant approval while cancellation is in flight.
        kind = self.decisions.get(session_id, "allow_once")
        option = next(option for option in options if option.kind == kind)
        return RequestPermissionResponse(
            outcome=AllowedOutcome(option_id=option.option_id, outcome="selected")
        )

    def permission_sessions(self) -> list[str]:
        return [params["sessionId"] for params in self.params("session/request_permission")]

    def text(self, session_id: str, kind: str = "agent_message_chunk") -> str:
        return "".join(
            content["text"]
            for params in self.params("session/update")
            if params["sessionId"] == session_id
            and (update := params["update"])["sessionUpdate"] == kind
            and (content := update["content"])["type"] == "text"
        )


@pytest.fixture
def workspaces(tmp_path: Path) -> tuple[Path, Path, Path]:
    launch = tmp_path.resolve() / "launch"
    a, b = launch / "A", launch / "B"
    a.mkdir(parents=True)
    b.mkdir()
    (launch.parent / "user-home").mkdir()
    return launch, a, b


@asynccontextmanager
async def _server(
    launch: Path, *flags: str, model: str = "passthrough"
) -> AsyncGenerator[tuple[ClientSideConnection, WorkspaceClient]]:
    # The SDK only forwards a basic environment by default. Use a fresh OS
    # home and leave the application home unset to exercise project-local stores.
    home = str(launch.parent / "user-home")
    client = WorkspaceClient()
    async with (
        asyncio.timeout(30),
        spawn_agent_process(
            client,
            sys.executable,
            "-c",
            "from fast_agent.cli.commands.acp import main; main()",
            "--model",
            model,
            *flags,
            cwd=launch,
            env={"HOME": home, "USERPROFILE": home, "APPDATA": home, "LOCALAPPDATA": home},
            observers=[client.observe],
        ) as (connection, _),
    ):
        await connection.initialize(
            protocol_version=1,
            client_capabilities=ClientCapabilities(
                fs=FileSystemCapabilities(read_text_file=True, write_text_file=True),
                terminal=True,
            ),
        )
        yield connection, client


async def _new(connection: ClientSideConnection, cwd: Path) -> str:
    return (await connection.new_session(cwd=str(cwd), mcp_servers=[])).session_id


async def _prompt(connection: ClientSideConnection, session: str, text: str) -> PromptResponse:
    return await connection.prompt(session_id=session, prompt=[TextContentBlock(text=text)])


def _tool(name: str, **arguments: str) -> str:
    return f"***CALL_TOOL {name} {json.dumps(arguments)}"


async def _turn(connection: ClientSideConnection, session: str, text: str) -> None:
    assert (await _prompt(connection, session, text)).stop_reason == "end_turn"


async def _listed(connection: ClientSideConnection, cwd: Path) -> set[str]:
    result = await connection.list_sessions(cwd=str(cwd))
    assert all(item.cwd == str(cwd) for item in result.sessions)
    return {item.session_id for item in result.sessions}


async def _load(
    connection: ClientSideConnection, client: WorkspaceClient, cwd: Path, session: str, *turns: str
) -> None:
    client.inbound.clear()
    await connection.load_session(cwd=str(cwd), session_id=session)
    for kind in ("user_message_chunk", "agent_message_chunk"):
        assert client.text(session, kind) == "".join(turns), (cwd, session, kind)
    assert {
        params["sessionId"]
        for params in client.params("session/update")
        if params["update"]["sessionUpdate"] in ("user_message_chunk", "agent_message_chunk")
    } <= {session}


@pytest.mark.parametrize("same_cwd", [False, True], ids=["distinct-workspaces", "same-workspace"])
async def test_session_history_isolation_across_restarts(
    workspaces: tuple[Path, Path, Path], same_cwd: bool
) -> None:
    launch, a, b = workspaces
    if same_cwd:
        b = a
    async with _server(launch) as (connection, _):
        session_a, session_b = await _new(connection, a), await _new(connection, b)
        assert session_a != session_b
        # B is live but idle throughout A's turn.
        await _turn(connection, session_a, "workspace A first turn")

    async with _server(launch) as (connection, client):
        ids_a, ids_b = await _listed(connection, a), await _listed(connection, b)
        allowed_ids_a = {session_a, session_b} if same_cwd else {session_a}
        assert {session_a} <= ids_a <= allowed_ids_a
        if not same_cwd:
            assert ids_b <= {session_b}
        await _load(connection, client, a, session_a, "workspace A first turn")
        if session_b in ids_b:
            await _load(connection, client, b, session_b)
        else:
            # Servers may defer writing a session until its first turn.
            session_b = await _new(connection, b)

        await _turn(connection, session_b, "workspace B first turn")
        await _turn(connection, session_a, "workspace A second turn")
        await _turn(connection, session_b, "workspace B second turn")

    async with _server(launch) as (connection, client):
        assert await _listed(connection, a) == ({session_a, session_b} if same_cwd else {session_a})
        assert await _listed(connection, b) == ({session_a, session_b} if same_cwd else {session_b})
        await _load(
            connection, client, a, session_a, "workspace A first turn", "workspace A second turn"
        )
        await _load(
            connection, client, b, session_b, "workspace B first turn", "workspace B second turn"
        )


@pytest.mark.parametrize("delegated", [False, True], ids=["native", "delegated"])
async def test_tools_use_the_requesting_workspaces(
    workspaces: tuple[Path, Path, Path], delegated: bool
) -> None:
    launch, a, b = workspaces
    markers = {cwd: f"marker-from-{cwd.name}" for cwd in (launch, a, b)}
    for cwd, marker in markers.items():
        (cwd / "where.txt").write_text(marker, encoding="utf-8")

    flags = ("-x", "--acp-client-tools") if delegated else ("-x",)
    async with _server(launch, *flags) as (connection, client):
        client.files.update({str(cwd / "where.txt"): marker for cwd, marker in markers.items()})
        session_a, session_b = await _new(connection, a), await _new(connection, b)
        sessions = [(session_a, a), (session_b, b)]
        for session, _ in sessions:
            await _turn(connection, session, _tool("read_text_file", path="where.txt"))
        shell = (
            _tool("execute", command="pwd", cwd=".") if delegated else _tool("bash", command="pwd")
        )
        for session, _ in reversed(sessions):
            await _turn(connection, session, shell)
        for session, cwd in sessions:
            await _turn(
                connection, session, _tool("write_text_file", path="new.txt", content=cwd.name)
            )

        file_requests = [
            request["toolCall"]
            for request in client.params("session/request_permission")
            if "path" in request["toolCall"]["rawInput"]
        ]
        assert len(file_requests) == 4
        for call in file_requests:
            assert call["locations"] == [{"path": call["rawInput"]["path"]}]
            assert (
                json.dumps(call["rawInput"]["path"], ensure_ascii=False)
                in call["content"][0]["content"]["text"]
            )
            assert all(
                update["title"] == call["title"]
                for params in client.params("session/update")
                if (update := params["update"]).get("toolCallId") == call["toolCallId"]
                and "title" in update
            )
        commands = [
            request["toolCall"]
            for request in client.params("session/request_permission")
            if "command" in request["toolCall"]["rawInput"]
        ]
        assert len(commands) == 2
        for command in commands:
            preview = command["content"][0]["content"]["text"]
            assert "pwd" in preview
            assert json.dumps(command["rawInput"]["cwd"], ensure_ascii=False) in preview

        reads = {(p["sessionId"], p["path"]) for p in client.params("fs/read_text_file")}
        writes = [(p["sessionId"], p["path"]) for p in client.params("fs/write_text_file")]
        terminals = [(p["sessionId"], p.get("cwd")) for p in client.params("terminal/create")]
        if delegated:
            expected_reads = {(sid, str(cwd / "where.txt")) for sid, cwd in sessions}
            expected_writes = [(sid, str(cwd / "new.txt")) for sid, cwd in sessions]
            assert terminals == [(sid, str(cwd)) for sid, cwd in reversed(sessions)]
            # A write may also read its destination to construct the preview diff.
            assert expected_reads <= reads <= expected_reads.union(expected_writes)
            assert writes == expected_writes
        else:
            assert not (reads or writes or terminals)
        for session, cwd in sessions:
            output = client.text(session)
            assert markers[cwd] in output
            assert all(marker not in output for path, marker in markers.items() if path != cwd)
            if delegated:
                assert client.files[str(cwd / "new.txt")] == cwd.name
                assert not (cwd / "new.txt").exists()
            else:
                assert str(cwd) in output
                assert (cwd / "new.txt").read_text(encoding="utf-8") == cwd.name
        assert not (launch / "new.txt").exists()
        assert client.permission_sessions() == [
            session_a,
            session_b,
            session_b,
            session_a,
            session_a,
            session_b,
        ]


async def test_saved_native_approval_does_not_cross_workspaces(
    workspaces: tuple[Path, Path, Path],
) -> None:
    launch, a, b = workspaces
    async with _server(launch, "-x") as (connection, client):
        session_a, session_b = await _new(connection, a), await _new(connection, b)
        client.decisions.update({session_a: "allow_always", session_b: "reject_once"})
        await _turn(
            connection, session_a, _tool("write_text_file", path="approved.txt", content="A")
        )
        await _turn(
            connection, session_b, _tool("write_text_file", path="approved.txt", content="B")
        )
        assert not (launch / "approved.txt").exists()
        assert not (b / "approved.txt").exists()
        assert (a / "approved.txt").read_text(encoding="utf-8") == "A"
        assert client.permission_sessions() == [session_a, session_b]

    async with _server(launch, "-x") as (connection, client):
        await connection.resume_session(session_id=session_b, cwd=str(b))
        await connection.resume_session(session_id=session_a, cwd=str(a))
        client.decisions.update({session_a: "reject_once", session_b: "reject_once"})
        await _turn(
            connection, session_b, _tool("write_text_file", path="approved.txt", content="B2")
        )
        await _turn(
            connection, session_a, _tool("write_text_file", path="approved.txt", content="A2")
        )
        assert not (launch / "approved.txt").exists()
        assert not (b / "approved.txt").exists()
        assert (a / "approved.txt").read_text(encoding="utf-8") == "A2"
        assert client.permission_sessions() == [session_b]


async def test_cancel_pending_native_write_leaves_no_mutation(
    workspaces: tuple[Path, Path, Path],
) -> None:
    launch, a, b = workspaces
    for cwd in workspaces:
        (cwd / "guarded.txt").write_text(cwd.name, encoding="utf-8")

    async with _server(launch, "-x") as (connection, client):
        session_a, session_b = await _new(connection, a), await _new(connection, b)
        client.blocked_session = session_a
        async with asyncio.TaskGroup() as group:
            prompt = group.create_task(
                _prompt(
                    connection,
                    session_a,
                    _tool("write_text_file", path="guarded.txt", content="changed"),
                )
            )
            pending = group.create_task(client.permission_pending.wait())
            await asyncio.wait({prompt, pending}, return_when=asyncio.FIRST_COMPLETED)
            for cwd in workspaces:
                assert (cwd / "guarded.txt").read_text(encoding="utf-8") == cwd.name
            assert pending.done(), "Write finished without asking for permission"
            assert not prompt.done()
            # B must finish a turn while A is still waiting for consent.
            await _turn(connection, session_b, "B is independent")
            assert client.text(session_b) == "B is independent"
            assert not prompt.done()
            await connection.cancel(session_id=session_a)
            result = await prompt
        assert result.stop_reason == "cancelled"
        assert client.permission_sessions() == [session_a]
        for cwd in workspaces:
            assert (cwd / "guarded.txt").read_text(encoding="utf-8") == cwd.name


async def _code(
    connection: ClientSideConnection, client: WorkspaceClient, session: str, code: str
) -> str:
    client.inbound.clear()
    await _turn(connection, session, _tool("exec_sandbox", code=code))
    return client.text(session)


@pytest.mark.skipif(os.name != "posix", reason="PTC requires a local POSIX environment")
async def test_ptc_files_use_routed_approval_when_acp_permissions_are_enabled(
    workspaces: tuple[Path, Path, Path],
) -> None:
    launch, a, _ = workspaces
    # Absolute to make this test independent of relative path resolution.
    path = a / "note.txt"
    marker = "temporary file marker"
    path.write_text(marker, encoding="utf-8")

    async with _server(launch, "-x", model="passthrough?ptc=on") as (connection, client):
        session = await _new(connection, a)
        assert "42" in await _code(connection, client, session, "6 * 7")

        for code in (
            f"from pathlib import Path\nPath({str(path)!r}).read_text()",
            f"with open({str(path)!r}, 'w'):\n    pass",
            f"from pathlib import Path\nPath({str(path)!r}).write_text('changed')",
        ):
            output = await _code(connection, client, session, code)
            assert "PermissionError" in output
            assert "permission-checked file tools" in output
            assert marker not in output
            assert client.permission_sessions() == []
            assert path.read_text(encoding="utf-8") == marker

        client.decisions[session] = "reject_once"
        read = f"await read_text_file(path={str(path)!r})"
        output = await _code(connection, client, session, read)
        assert "declined" in output
        assert marker not in output
        assert client.permission_sessions() == [session]

        edit = f"await edit_file(path={str(path)!r}, old_string={marker!r}, new_string='approved')"
        assert "declined" in await _code(connection, client, session, edit)
        assert client.permission_sessions() == [session]
        assert path.read_text(encoding="utf-8") == marker

        client.decisions[session] = "allow_once"
        assert marker in await _code(connection, client, session, read)
        assert client.permission_sessions() == [session]
        await _code(connection, client, session, edit)
        assert client.permission_sessions() == [session]
        assert path.read_text(encoding="utf-8") == "approved"


@pytest.mark.skipif(os.name != "posix", reason="PTC requires a local POSIX environment")
async def test_ptc_direct_file_access_is_unchanged_without_acp_permissions(
    workspaces: tuple[Path, Path, Path],
) -> None:
    launch, a, _ = workspaces
    path = a / "note.txt"
    path.write_text("original", encoding="utf-8")
    async with _server(launch, "-x", "--no-permissions", model="passthrough?ptc=on") as (
        connection,
        client,
    ):
        session = await _new(connection, a)
        code = f"from pathlib import Path\np = Path({str(path)!r})\np.write_text(p.read_text() + ' edited')"
        await _code(connection, client, session, code)
        assert path.read_text(encoding="utf-8") == "original edited"
        assert client.permission_sessions() == []
