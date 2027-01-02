"""Exclusive local ACP endpoint for the experimental v9 session journal.

No v8 manager, discovery, implicit "latest", or client-supplied resources. A
client attaches one lease per exact external ID until session/close or EOF.
"""

from __future__ import annotations

import asyncio
import os
import sys
from contextlib import AsyncExitStack, ExitStack, contextmanager, redirect_stdout
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from typing import TYPE_CHECKING, Any, cast

from acp import PROTOCOL_VERSION, run_agent
from acp.exceptions import RequestError
from acp.schema import (
    AgentCapabilities,
    AgentMessageChunk,
    CloseSessionResponse,
    ForkSessionResponse,
    Implementation,
    InitializeResponse,
    ListSessionsResponse,
    LoadSessionResponse,
    NewSessionResponse,
    PromptResponse,
    ResumeSessionResponse,
    SessionCapabilities,
    SessionCloseCapabilities,
    SessionForkCapabilities,
    SessionInfo,
    SessionInfoUpdate,
    SessionListCapabilities,
    SessionResumeCapabilities,
    TextContentBlock,
)

from fast_agent.session.journal import catalog, commands, wire
from fast_agent.session.journal.host import JournalHost
from fast_agent.session.journal.runtime import fence
from fast_agent.session.journal.sandbox import SandboxPolicyError
from fast_agent.session.journal.storage import Paused, Stopped
from fast_agent.session.locking import SessionBusyError

from .common import map_llm_stop_reason_to_acp
from .journal_history import history, visible

if TYPE_CHECKING:
    from collections.abc import Generator
    from typing import BinaryIO

    from acp import Agent, Client

    from fast_agent.acp.types import ACPContentBlock
    from fast_agent.session.journal.runtime import LocalSession


def _busy() -> RequestError:
    return RequestError(-31900, "Journal session is busy")


@dataclass(slots=True)
class _Attachment:
    live: LocalSession
    resources: AsyncExitStack
    replaying: bool = False
    prompt: asyncio.Task[PromptResponse] | None = None

    def require_idle(self) -> None:
        if self.replaying or self.prompt is not None:
            raise _busy()

    async def close(self) -> None:
        if self.prompt is not None:
            self.prompt.cancel()
            await asyncio.gather(self.prompt, return_exceptions=True)
        await self.resources.aclose()


class _JournalAgent:
    def __init__(self, host: JournalHost, output: ExitStack) -> None:
        self._host = host
        self._output = output
        self._initialized = False
        self._sessions: dict[str, _Attachment] = {}
        # A slash can never occur in a v8 session ID. The scope is a routing
        # check, not authentication; the local stdio peer is trusted.
        scope = sha256(os.fsencode(host.home) + b"\0" + os.fsencode(host.workspace))
        self._prefix = f"journal-v9/{scope.hexdigest()}/"

    def on_connect(self, conn: Client) -> None:
        # run_agent has already opened its own protocol streams. Do not let
        # model/library print() output share the SDK's NDJSON transport.
        self._output.enter_context(redirect_stdout(sys.stderr))
        self._client = conn

    async def initialize(self, protocol_version: int, **kwargs: Any) -> InitializeResponse:
        # Return our supported version even if the client requests a newer one.
        self._initialized = True
        return InitializeResponse(
            protocol_version=PROTOCOL_VERSION,
            agent_info=Implementation(name="fast-agent-journal", version=version("fast-agent-mcp")),
            agent_capabilities=AgentCapabilities(
                load_session=True,
                session_capabilities=SessionCapabilities(
                    list=SessionListCapabilities(),
                    resume=SessionResumeCapabilities(),
                    fork=SessionForkCapabilities(),
                    close=SessionCloseCapabilities(),
                ),
            ),
            auth_methods=[],
        )

    def _external(self, manifest: wire.Manifest) -> str:
        return f"{self._prefix}{manifest.session_id}/{manifest.instance}"

    def _parse(self, address: str) -> tuple[str, str]:
        prefix, _, instance = address.rpartition("/")
        scope, _, sid = prefix.rpartition("/")
        if scope + "/" != self._prefix:
            raise RequestError.session_not_found(address)
        try:
            return (
                wire.FILE_ID.validate_python(sid, strict=True),
                wire.FILE_ID.validate_python(instance, strict=True),
            )
        except ValueError as exc:
            raise RequestError.session_not_found(address) from exc

    @contextmanager
    def _request(self, address: str | None = None) -> Generator[None]:
        if not self._initialized:
            raise RequestError.invalid_request({"reason": "Initialize the connection first"})
        try:
            yield
        except RequestError:
            raise
        except SessionBusyError as exc:
            raise _busy() from exc
        except FileNotFoundError as exc:
            if address is not None:
                raise RequestError.session_not_found(address) from exc
            raise RequestError.resource_not_found() from exc
        except (Paused, Stopped) as exc:
            raise RequestError.invalid_request({"reason": "Retry or reopen the journal"}) from exc
        except SandboxPolicyError as exc:
            raise RequestError.invalid_params({"reason": str(exc)}) from exc
        except ValueError as exc:
            raise RequestError.invalid_params({"reason": "Invalid journal operation"}) from exc
        except Exception as exc:
            # The SDK otherwise sends exception text, including provider details.
            raise RequestError.internal_error({"reason": "Journal operation failed"}) from exc

    def _options(
        self,
        cwd: str,
        *,
        mcp_servers: object = None,
        system_prompt: object = None,
        additional_directories: object = None,
        config_options: object = None,
        **kwargs: Any,
    ) -> None:
        if cwd != str(self._host.workspace):
            raise RequestError.invalid_params({"reason": "Expected the fixed journal workspace"})
        if (
            mcp_servers
            or system_prompt is not None
            or additional_directories
            or config_options
            or kwargs
        ):
            raise RequestError.invalid_params({"reason": "Unsupported journal session options"})

    def _attached(self, address: str) -> _Attachment:
        attachment = self._sessions.get(address)
        if attachment is None:
            raise RequestError.session_not_found(address)
        return attachment

    async def _replay(self, address: str, pinned: catalog.Pinned) -> None:
        updates = await asyncio.to_thread(history, pinned)
        await self._client.session_update(
            session_id=address,
            update=SessionInfoUpdate(
                title=pinned.snapshot.view.title,
                updated_at=pinned.snapshot.manifest.updated.isoformat(),
            ),
        )
        for update in updates:
            await self._client.session_update(session_id=address, update=update)

    async def _attach(
        self, sid: str | None = None, *, instance: str | None = None, replay: bool = False
    ) -> str:
        # Keep a failed or cancelled load out of the registry and drop its lease.
        async with AsyncExitStack() as stack:
            live = await stack.enter_async_context(
                self._host.session(sid, expected_instance=instance)
            )
            address = self._external(live.snapshot.manifest)
            if replay:
                await self._replay(address, catalog.pin(live.snapshot))
            self._sessions[address] = _Attachment(live, stack.pop_all())
            return address

    async def new_session(self, cwd: str, **kwargs: Any) -> NewSessionResponse:
        with self._request():
            self._options(cwd, **kwargs)
            return NewSessionResponse(session_id=await self._attach())

    async def list_sessions(
        self,
        cwd: str | None = None,
        cursor: str | None = None,
        archived: str | None = None,
        **kwargs: Any,
    ) -> ListSessionsResponse:
        with self._request():
            if cwd is not None:
                self._options(cwd)
            if cursor is not None or archived not in (None, "exclude") or kwargs:
                raise RequestError.invalid_params({"reason": "Unsupported journal list options"})
            index = await asyncio.to_thread(self._host.list_sessions)
            return ListSessionsResponse(
                sessions=[
                    SessionInfo(
                        session_id=self._external(item),
                        cwd=str(self._host.workspace),
                        updated_at=item.updated.isoformat(),
                    )
                    for item in index.sessions
                ]
            )

    async def _restore(self, address: str, *, replay: bool) -> None:
        sid, instance = self._parse(address)
        attachment = self._sessions.get(address)
        if attachment is None:
            await self._attach(sid, instance=instance, replay=replay)
            return
        attachment.require_idle()
        attachment.replaying = True
        try:
            pinned = await asyncio.to_thread(self._host.read, sid)
            if pinned.snapshot.manifest != attachment.live.snapshot.manifest:
                raise RequestError.session_not_found(address)
            if replay:
                await self._replay(address, pinned)
        finally:
            attachment.replaying = False

    async def load_session(self, cwd: str, session_id: str, **kwargs: Any) -> LoadSessionResponse:
        with self._request(session_id):
            self._options(cwd, **kwargs)
            await self._restore(session_id, replay=True)
            return LoadSessionResponse()

    async def resume_session(
        self, session_id: str, cwd: str, **kwargs: Any
    ) -> ResumeSessionResponse:
        with self._request(session_id):
            self._options(cwd, **kwargs)
            await self._restore(session_id, replay=False)
            return ResumeSessionResponse()

    async def fork_session(
        self, session_id: str, cwd: str, cursor_id: str | None = None, **kwargs: Any
    ) -> ForkSessionResponse:
        with self._request(session_id):
            self._options(cwd, **kwargs)
            if cursor_id is not None:
                raise RequestError.invalid_params({"reason": "Fork cursors are not supported"})
            sid, instance = self._parse(session_id)
            # A fork reads a committed prefix, even during a live source turn.
            child = await self._host.fork(sid, expected_instance=instance)
            return ForkSessionResponse(session_id=await self._attach(child))

    async def _turn(self, address: str, live: LocalSession, text: str) -> PromptResponse:
        title = live.view.title
        reply = await commands.dispatch(live, text)
        if live.view.title != title:
            await self._client.session_update(
                session_id=address, update=SessionInfoUpdate(title=live.view.title)
            )
        if reply.response is not None:
            reason = map_llm_stop_reason_to_acp(reply.response.stop_reason)
            content = list(visible(reply.response.content))
        else:
            reason = "end_turn"
            message = reply.text
            if reply.fork_id is not None:
                child = await asyncio.to_thread(self._host.read, reply.fork_id)
                message = f"Forked session: {self._external(child.snapshot.manifest)}"
            if reply.draft is not None:
                message += f"\n\n{reply.draft}"
            content = [TextContentBlock(text=message)]
        if reason != "cancelled" and not any(
            not isinstance(c, TextContentBlock) or c.text.strip() for c in content
        ):
            raise RequestError.internal_error({"reason": "No visible journal response"})
        for block in content:
            await self._client.session_update(
                session_id=address, update=AgentMessageChunk(content=block)
            )
        return PromptResponse(stop_reason=reason)

    async def prompt(
        self, session_id: str, prompt: list[ACPContentBlock], **kwargs: Any
    ) -> PromptResponse:
        with self._request(session_id):
            attachment = self._attached(session_id)
            attachment.require_idle()
            if (
                kwargs
                or len(prompt) != 1
                or not isinstance(prompt[0], TextContentBlock)
                or not prompt[0].text.strip()
                or prompt[0].annotations is not None
                or prompt[0].field_meta
            ):
                raise RequestError.invalid_params({"reason": "Expected one plain text block"})
            # Cancel only this turn, not the SDK's request or another session.
            task = asyncio.create_task(self._turn(session_id, attachment.live, prompt[0].text))
            attachment.prompt = task
            try:
                return await task
            except asyncio.CancelledError:
                # Only session/cancel has an ACP stop reason. Let the SDK
                # handle cancellation of the request itself (including EOF).
                caller = asyncio.current_task()
                if caller is not None and caller.cancelling():
                    raise
                return PromptResponse(stop_reason="cancelled")
            finally:
                attachment.prompt = None

    async def cancel(self, session_id: str, **kwargs: Any) -> None:
        with self._request(session_id):
            if task := self._attached(session_id).prompt:
                task.cancel()

    async def close_session(self, session_id: str, **kwargs: Any) -> CloseSessionResponse:
        with self._request(session_id):
            attachment = self._attached(session_id)
            if attachment.replaying:
                raise _busy()
            del self._sessions[session_id]
            await fence(attachment.close())
            return CloseSessionResponse()

    async def shutdown(self) -> None:
        self._initialized = False
        async with AsyncExitStack() as cleanup:
            for attachment in self._sessions.values():
                cleanup.push_async_callback(attachment.close)
            self._sessions.clear()


class _ProtocolPipe(asyncio.WriteTransport):
    """Write complete frames to a reserved Windows descriptor, not sys.stdout."""

    def __init__(self, pipe: BinaryIO) -> None:
        super().__init__()
        self.pipe = pipe
        self.closed = False

    def write(self, data: bytes | bytearray | memoryview) -> None:
        self.pipe.write(data)
        self.pipe.flush()

    def close(self) -> None:
        self.closed = True

    def is_closing(self) -> bool:
        return self.closed


async def _serve_windows(agent: Agent, pipe: BinaryIO) -> None:
    # Windows ACP uses a thread for stdin and looks up sys.stdout at write
    # time. Keep the SDK reader, but route frames independently of print().
    from acp import stdio_streams

    reader, stdout = await stdio_streams()
    writer = asyncio.StreamWriter(
        _ProtocolPipe(pipe), asyncio.StreamReaderProtocol(reader), None, asyncio.get_running_loop()
    )
    try:
        await run_agent(agent, writer, reader, use_unstable_protocol=True)
    finally:
        writer.close()
        stdout.close()
        await stdout.wait_closed()


async def run_server(host: JournalHost, *, exclusive: bool) -> None:
    """Serve a single trusted local stdio connection, only with explicit v9 routing."""
    if exclusive is not True or type(host) is not JournalHost:
        raise ValueError("Journal ACP requires one exclusive v9 host (--exclusive-v9)")
    if os.name not in ("posix", "nt"):
        raise NotImplementedError("Journal ACP requires local POSIX or Windows storage and stdio")
    with ExitStack() as output:
        # Reserve the original pipe for the SDK. Cached writers (including fd 1
        # and subprocesses) go to stderr too, not just Python's current stdout.
        stdout = sys.stdout
        stdout.flush()
        fd = stdout.fileno()
        protocol = output.enter_context(os.fdopen(os.dup(fd), "w", encoding="utf-8"))
        output.callback(os.dup2, protocol.fileno(), fd, inheritable=os.get_inheritable(fd))
        os.dup2(sys.stderr.fileno(), fd)
        output.callback(stdout.flush)
        output.enter_context(redirect_stdout(protocol))
        agent = _JournalAgent(host, output)
        try:
            # Unadvertised methods (including authentication) remain SDK -32601.
            # The installed SDK currently gates session/fork behind this flag.
            if sys.platform == "win32":
                await _serve_windows(cast("Agent", agent), cast("BinaryIO", protocol.buffer))
            else:
                await run_agent(cast("Agent", agent), use_unstable_protocol=True)
        finally:
            await fence(agent.shutdown())
