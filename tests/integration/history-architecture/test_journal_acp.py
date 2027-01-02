"""Actual ACP SDK over local stdio streams, with a real offline journal owner."""

from __future__ import annotations

import asyncio
import os
import shutil
import socket
import sys
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import pytest
from acp import PROTOCOL_VERSION, connect_to_agent
from acp.exceptions import RequestError
from acp.schema import (
    AgentMessageChunk,
    Annotations,
    ImageContentBlock,
    McpServerStdio,
    ResourceContentBlock,
    SessionInfoUpdate,
    SystemPrompt,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    UserMessageChunk,
)

from fast_agent.acp.server.journal import run_server
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.session.journal.catalog import Pinned
from fast_agent.session.journal.host import JournalHost
from fast_agent.session.locking import SessionBusyError
from tests.support.journal import scripted_session

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

    from acp import Client
    from acp.client import ClientSideConnection

    from fast_agent.acp.types import ACPContentBlock
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended

pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="local journal requires POSIX storage"),
]


@pytest.fixture
def host(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> JournalHost:
    def offline(*args: object, **kwargs: object) -> None:
        pytest.fail("unexpected network access")

    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.setattr(socket, "getaddrinfo", offline)
    return JournalHost(workspace / ".fast-agent", workspace, "passthrough")


class Updates:
    def __init__(self, stdout_fd: int) -> None:
        self.stdout_fd = stdout_fd
        self.events: list[tuple[str, Any]] = []

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        self.events.append((session_id, update))

    def texts(self, address: str, role: type = AgentMessageChunk) -> list[str]:
        return [
            update.content.text
            for key, update in self.events
            if key == address and isinstance(update, role)
        ]


@asynccontextmanager
async def endpoint(host: JournalHost) -> AsyncGenerator[tuple[ClientSideConnection, Updates]]:
    # Exercise real ACP serialization, method registration and EOF handling,
    # with no subprocess, real terminal, network or default v8 server.
    requests, stdin_socket = socket.socketpair()
    replies, stdout_socket = socket.socketpair()
    with (
        stdin_socket,
        stdout_socket,
        stdin_socket.makefile("r") as stdin,
        os.fdopen(os.dup(stdout_socket.fileno()), "w") as stdout,
        pytest.MonkeyPatch.context() as patch,
    ):
        patch.setattr(sys, "stdin", stdin)
        patch.setattr(sys, "stdout", stdout)
        _, writer = await asyncio.open_connection(sock=requests)
        reader, sink = await asyncio.open_connection(sock=replies)
        task = asyncio.create_task(run_server(host, exclusive=True))
        updates = Updates(stdout.fileno())
        try:
            async with (
                asyncio.timeout(20),
                connect_to_agent(
                    cast("Client", updates), writer, reader, use_unstable_protocol=True
                ) as conn,
            ):
                yield conn, updates
        finally:
            writer.close()
            await writer.wait_closed()
            sink.close()
            await sink.wait_closed()
            await asyncio.wait_for(task, timeout=10)


def text(value: str) -> TextContentBlock:
    return TextContentBlock(text=value)


async def test_exclusive_and_fixed_capabilities(host: JournalHost) -> None:
    cwd = str(host.workspace)
    with pytest.raises(ValueError, match="exclusive"):
        await run_server(host, exclusive=False)
    with pytest.raises(ValueError, match="exclusive"):
        await run_server(cast("JournalHost", object()), exclusive=True)
    async with endpoint(host) as (conn, _):
        with pytest.raises(RequestError) as exc:
            await conn.new_session(cwd)
        assert exc.value.code == -32600
        init = await conn.initialize(PROTOCOL_VERSION + 1)
        assert init.protocol_version == PROTOCOL_VERSION
        assert not init.auth_methods and init.agent_capabilities
        assert init.agent_capabilities.load_session
        caps = init.agent_capabilities.session_capabilities
        assert caps and caps.list and caps.resume and caps.fork and caps.close
        with pytest.raises(RequestError) as exc:
            await conn.authenticate("unsupported")
        assert exc.value.code == -32601
        invalid: tuple[dict[str, Any], ...] = (
            {"cwd": str(host.workspace.parent)},
            {"cwd": "."},
            {"cwd": cwd, "additional_directories": [cwd]},
            {"cwd": cwd, "system_prompt": SystemPrompt(mode="append", content=[text("x")])},
            {"cwd": cwd, "mcp_servers": [McpServerStdio(name="x", command="/x", args=[], env=[])]},
            {"cwd": cwd, "store": "v8"},
        )
        for options in invalid:
            with pytest.raises(RequestError) as exc:
                await conn.new_session(**options)
            assert exc.value.code == -32602
        assert (await conn.list_sessions()).sessions == []
        with pytest.raises(RequestError):
            await conn.list_sessions(cwd=str(host.workspace.parent))
        address = (await conn.new_session(cwd)).session_id
        unsupported: tuple[list[ACPContentBlock], ...] = (
            [],
            [text("")],
            [text("one"), text("two")],
            [ImageContentBlock(data="AA==", mime_type="image/png")],
            [ResourceContentBlock(name="outside", uri="file:///outside")],
            [TextContentBlock(text="hidden", annotations=Annotations(audience=["user"]))],
            [text("/not-a-command")],
        )
        for prompt in unsupported:
            with pytest.raises(RequestError) as exc:
                await conn.prompt(address, prompt)
            assert exc.value.code == -32602
        pinned = await asyncio.to_thread(host.read, address.split("/")[-2])
        assert not await asyncio.to_thread(pinned.messages)


async def test_no_legacy_unknown_stale_or_foreign_target(host: JournalHost) -> None:
    cwd = str(host.workspace)
    async with endpoint(host) as (conn, _):
        await conn.initialize(PROTOCOL_VERSION)
        address = (await conn.new_session(cwd)).session_id
        await conn.close_session(address)
        scope, raw, instance = address.rsplit("/", 2)
        assert scope.startswith("journal-v9/")
        # A v8 directory with a colliding raw identifier is neither consulted nor modified.
        legacy = host.home / "sessions" / raw / "session.json"
        legacy.parent.mkdir(parents=True)
        legacy.write_bytes(b"legacy")
        for bad in (
            raw,
            "latest",
            "journal-v8/" + raw,
            f"{scope}/latest/{instance}",
            f"{scope}/../{instance}",
            f"{scope}/{raw}/{'0' * 32}",
            f"{scope}/{'0' * 32}/{instance}",
        ):
            with pytest.raises(RequestError):
                await conn.resume_session(bad, cwd)
            with pytest.raises(RequestError):
                await conn.fork_session(bad, cwd)
        with pytest.raises(RequestError):
            await conn.prompt(address, [text("not attached")])
        await conn.resume_session(address, cwd)
        await conn.prompt(address, [text("journal only")])
        assert [s.session_id for s in (await conn.list_sessions()).sessions] == [address]
        assert legacy.read_bytes() == b"legacy"

    clone = replace(host, home=host.workspace / "copy")
    shutil.copytree(host.home, clone.home)
    async with endpoint(clone) as (conn, _):
        await conn.initialize(PROTOCOL_VERSION)
        assert (await conn.list_sessions()).sessions[0].session_id != address
        with pytest.raises(RequestError):
            await conn.load_session(cwd, address)

    other = replace(host, workspace=host.workspace.parent)
    async with endpoint(other) as (conn, _):
        await conn.initialize(PROTOCOL_VERSION)
        assert not (await conn.list_sessions()).sessions
        different = (await conn.new_session(str(other.workspace))).session_id
        forged = different.rsplit("/", 2)[0] + f"/{raw}/{instance}"
        with pytest.raises(RequestError):
            await conn.resume_session(forged, str(other.workspace))


async def test_exact_owner_and_selected_history_after_restart(host: JournalHost) -> None:
    cwd = str(host.workspace)
    async with endpoint(host) as (conn, updates):
        await conn.initialize(PROTOCOL_VERSION)
        a = (await conn.new_session(cwd)).session_id
        b = (await conn.new_session(cwd)).session_id
        await asyncio.gather(conn.prompt(a, [text("A")]), conn.prompt(b, [text("B")]))
        assert updates.texts(a) == ["A"] and updates.texts(b) == ["B"]
        await conn.prompt(a, [text("displaced")])
        await conn.prompt(a, [text("/history rewind 2")])
        assert "displaced" in updates.texts(a)[-1]
        await conn.prompt(a, [text("/session title Example")])
        with pytest.raises(SessionBusyError):
            async with host.session(a.split("/")[-2]):
                pytest.fail("ACP lease lost")
    async with endpoint(host) as (conn, updates):
        await conn.initialize(PROTOCOL_VERSION)
        await conn.resume_session(b, cwd)
        assert updates.events == []
        await conn.load_session(cwd, a)
        assert updates.texts(a, UserMessageChunk) == ["A"]
        assert updates.texts(a) == ["A"]
        info = updates.events[0][1]
        assert isinstance(info, SessionInfoUpdate) and info.title == "Example"
        await conn.prompt(a, [text("/history branch switch b1")])
        updates.events.clear()
        await conn.load_session(cwd, a)
        assert updates.texts(a, UserMessageChunk) == ["A", "displaced"]
        await conn.load_session(cwd, b)
        assert updates.texts(b, UserMessageChunk) == ["B"]
        await conn.prompt(b, [text("/session fork")])
        child = updates.texts(b)[-1].split()[-1]
        assert child != b and child.startswith("journal-v9/")
        await conn.load_session(cwd, child)
        assert updates.texts(child, UserMessageChunk) == ["B"]


async def test_busy_fork_cancel_close_and_disconnect(
    host: JournalHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    cwd = str(host.workspace)
    generate = PassthroughLLM.generate
    entered = asyncio.Event()
    drained = asyncio.Event()

    async def block(
        llm: PassthroughLLM, messages: list[PromptMessageExtended], *args: Any, **kwargs: Any
    ) -> PromptMessageExtended:
        if messages[-1].first_text() == "block":
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                drained.set()
        return await generate(llm, messages, *args, **kwargs)

    monkeypatch.setattr(PassthroughLLM, "generate", block)
    async with endpoint(host) as (conn, updates):
        await conn.initialize(PROTOCOL_VERSION)
        a = (await conn.new_session(cwd)).session_id
        b = (await conn.new_session(cwd)).session_id
        await conn.prompt(a, [text("base")])
        running = asyncio.create_task(conn.prompt(a, [text("block")]))
        await entered.wait()
        with pytest.raises(RequestError) as exc:
            await conn.prompt(a, [text("overlap")])
        assert exc.value.code == -31900
        with pytest.raises(RequestError) as exc:
            await conn.load_session(cwd, a)
        assert exc.value.code == -31900
        await conn.cancel(b)
        await conn.prompt(b, [text("other")])
        assert updates.texts(b) == ["other"] and not running.done()
        child = (await conn.fork_session(a, cwd)).session_id
        await conn.load_session(cwd, child)
        # The typed input committed before the stalled provider request.
        assert updates.texts(child, UserMessageChunk) == ["base", "block"]
        await conn.prompt(child, [text("/repair")])
        await conn.cancel(a)
        assert (await running).stop_reason == "cancelled" and drained.is_set()
        for closing in [True, False]:
            entered.clear()
            drained.clear()
            running = asyncio.create_task(conn.prompt(a, [text("block")]))
            await entered.wait()
            if closing:
                await conn.close_session(a)
                assert (await running).stop_reason == "cancelled" and drained.is_set()
                await conn.resume_session(a, cwd)
    await asyncio.gather(running, return_exceptions=True)
    assert drained.is_set()
    for address in (a, b, child):
        async with host.session(address.split("/")[-2]) as live:
            assert not live.history.head().in_progress
            if address == a:
                assert live.history.head().cause == "cancelled"


async def test_replay_tools_as_history_not_user_prompts(host: JournalHost) -> None:
    async with scripted_session(host.workspace, "42", None) as (live, _):
        await live.send("calculate")
    async with endpoint(host) as (conn, updates):
        await conn.initialize(PROTOCOL_VERSION)
        address = (await conn.list_sessions()).sessions[0].session_id
        await conn.load_session(str(host.workspace), address)
        assert updates.texts(address, UserMessageChunk) == ["calculate"]
        call, result = [
            update
            for _, update in updates.events
            if isinstance(update, (ToolCallStart, ToolCallProgress))
        ]
        assert call.tool_call_id == result.tool_call_id and result.status == "completed"


async def test_resume_reports_disabled_ptc_policy(host: JournalHost) -> None:
    pytest.importorskip("pydantic_monty")
    async with scripted_session(host.workspace, 'await store("ordinary", 42)', None) as (live, _):
        await live.send("saved transcript")

    (host.workspace / "fast-agent.yaml").write_text("ptc: {enabled: false}\n")
    async with endpoint(host) as (conn, updates):
        await conn.initialize(PROTOCOL_VERSION)
        address = (await conn.list_sessions()).sessions[0].session_id
        with pytest.raises(RequestError) as error:
            await conn.resume_session(address, str(host.workspace))
        assert error.value.code == -32602
        assert isinstance(error.value.data, dict)
        assert "saved PTC values" in error.value.data["reason"]
        assert not updates.events


async def test_replay_failure_releases_owner_and_diagnostics_stay_off_stdout(
    host: JournalHost, capfd: pytest.CaptureFixture[str]
) -> None:
    cwd = str(host.workspace)
    async with endpoint(host) as (conn, updates):
        await conn.initialize(PROTOCOL_VERSION)
        address = (await conn.new_session(cwd)).session_id
        await conn.close_session(address)

        def fail(*args: Any) -> None:
            print("diagnostic from print", flush=True)
            os.write(updates.stdout_fd, b"diagnostic from cached descriptor\n")
            raise RuntimeError("private exception details")

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(Pinned, "messages", fail)
            with pytest.raises(RequestError) as exc:
                await conn.load_session(cwd, address)
            assert exc.value.code == -32603 and "private" not in str(exc.value.data)
        assert not updates.events
        diagnostics = capfd.readouterr().err
        assert "diagnostic from print" in diagnostics
        assert "diagnostic from cached descriptor" in diagnostics
        async with host.session(address.split("/")[-2]):
            with pytest.raises(RequestError) as exc:
                await conn.resume_session(address, cwd)
            assert exc.value.code == -31900
        await conn.load_session(cwd, address)
