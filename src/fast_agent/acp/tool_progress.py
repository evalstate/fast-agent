"""
ACP Tool Progress Tracking

Provides integration between MCP tool execution and ACP tool call notifications.
When MCP tools execute and report progress, this module:
1. Sends initial tool_call notifications to the ACP client
2. Updates with progress via tool_call_update notifications
3. Handles status transitions (pending -> in_progress -> completed/failed)
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from acp.contrib import ToolCallTracker
from acp.schema import ContentToolCallContent, TextContentBlock
from mcp_types import ContentBlock as MCPContentBlock
from mcp_types import TextContent

from fast_agent.acp.content_conversion import convert_mcp_content_to_acp
from fast_agent.acp.tool_call_context import get_acp_tool_call_meta
from fast_agent.acp.tool_kind_inference import infer_tool_kind
from fast_agent.acp.tool_titles import build_tool_title
from fast_agent.core.logging.logger import get_logger
from fast_agent.mcp.common import get_resource_name, get_server_name, is_namespaced_name
from fast_agent.tool_activity_presentation import hosted_tool_outcome, is_provider_hosted_tool
from fast_agent.ui.tool_call_ids import format_tool_call_id

if TYPE_CHECKING:
    from acp import AgentSideConnection
    from acp.schema import ToolCallStart

logger = get_logger(__name__)


def _display_tool_id(tool_id: str | None) -> str:
    return format_tool_call_id(tool_id) or "unknown"


def _merge_meta(
    existing: dict[str, Any] | None, incoming: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Merge ACP `_meta` dictionaries.

    ACP reserves `_meta` for extensibility; clients must treat keys as opaque.
    We merge ours over any existing meta (if present).
    """

    if not existing and not incoming:
        return None
    merged: dict[str, Any] = {}
    if existing:
        merged.update(existing)
    if incoming:
        merged.update(incoming)
    return merged or None


def _attach_acp_meta(update: Any) -> None:
    """Attach contextual `_meta` (if any) to an ACP update model in-place."""

    meta = get_acp_tool_call_meta()
    if not meta:
        return

    # Avoid creating self-referential parent links (common when we scope an entire
    # subagent run under its own tool call id for nesting). Clients can treat
    # `parentToolCallId` as a tree edge; self edges are useless and can break UIs.
    tool_call_id = getattr(update, "tool_call_id", None)
    parent = meta.get("parentToolCallId")
    if tool_call_id and parent and tool_call_id == parent:
        meta = {k: v for k, v in meta.items() if k != "parentToolCallId"}
        if not meta:
            return

    # ACP python SDK uses `field_meta` as the internal attribute name for `_meta`.
    existing = getattr(update, "field_meta", None)
    merged = _merge_meta(existing, meta)
    if merged is not None:
        try:
            update.field_meta = merged
        except Exception:
            # Meta should never break tool call updates.
            return


@dataclass(slots=True)
class _ToolStream:
    """One writer serializes the pending notification, argument deltas and hosted stop."""

    hosted: bool
    task: asyncio.Task[None] | None = None
    chunks: int = 0
    pending: list[str] = field(default_factory=list)
    closed: bool = False
    success: bool = True

    @property
    def terminal(self) -> bool:
        # For local tools a closed stream means only that the input is complete.
        return self.hosted and self.closed


@dataclass(slots=True)
class _ToolCall:
    tracker_id: str
    call_id: str
    tool_use_id: str | None
    title: str
    arguments: dict[str, Any] | None
    stream: _ToolStream | None = None
    finishing: bool = False


class ACPToolProgressManager:
    """Share a tool call across provider streaming, permissions and MCP execution."""

    def __init__(self, connection: AgentSideConnection, session_id: str) -> None:
        self._connection = connection
        self._session_id = session_id
        self._tracker = ToolCallTracker()
        # Both indexes refer to the same record. Register and remove it synchronously
        # on the session loop so no other event can observe a partially updated call.
        self._by_call_id: dict[str, _ToolCall] = {}
        self._by_use_id: dict[str, _ToolCall] = {}

    def _start_call(
        self,
        name: str,
        title: str,
        tool_use_id: str | None,
        arguments: dict[str, Any] | None = None,
    ) -> tuple[_ToolCall, ToolCallStart]:
        tracker_id = str(uuid.uuid4())
        start = self._tracker.start(
            external_id=tracker_id,
            title=title,
            kind=infer_tool_kind(name, arguments),
            status="pending",
            content=[],
            raw_input=arguments,
        )
        call = _ToolCall(tracker_id, start.tool_call_id, tool_use_id, title, arguments)
        self._by_call_id[call.call_id] = call
        if tool_use_id:
            self._by_use_id[tool_use_id] = call
        return call, start

    def _forget_call(self, call: _ToolCall) -> None:
        if self._by_call_id.pop(call.call_id, None) is None:
            return
        self._tracker.forget(call.tracker_id)
        if call.tool_use_id and self._by_use_id.get(call.tool_use_id) is call:
            del self._by_use_id[call.tool_use_id]

    async def _pending_call(self, tool_use_id: str) -> _ToolCall | None:
        call = self._by_use_id.get(tool_use_id)
        if call is not None and call.stream is not None and call.stream.task is not None:
            # A cancelled permission request must not cancel the session's writer.
            await asyncio.shield(call.stream.task)
            # A hosted stop may have completed the call while we waited.
            return self._by_use_id.get(tool_use_id)
        return call

    async def _send(self, update: Any, *, what: str, error_name: str) -> None:
        """Send a session update; notification failures must never break tool execution."""
        try:
            _attach_acp_meta(update)
            await self._connection.session_update(session_id=self._session_id, update=update)
        except Exception as e:
            logger.error(f"Error sending {what}: {e}", name=error_name, exc_info=True)

    async def get_tool_call_id_for_tool_use(self, tool_use_id: str) -> str | None:
        """
        Get the ACP toolCallId for a given LLM tool_use_id, or None if no notification exists.

        Used by the permission handler so the permission request references the same
        toolCallId as any existing streaming notification.
        """
        call = await self._pending_call(tool_use_id)
        return call.call_id if call else None

    async def ensure_tool_call_exists(
        self,
        tool_use_id: str,
        tool_name: str,
        server_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> str:
        """
        Ensure a tool call notification exists for the given tool_use_id.

        Returns the toolCallId of an existing (streamed) notification, or creates a new
        pending notification for the non-streaming case (e.g. before sending diffs).
        """
        existing = await self.get_tool_call_id_for_tool_use(tool_use_id)
        if existing:
            return existing

        return await self.on_tool_start(tool_name, server_name, arguments, tool_use_id)

    def handle_tool_stream_event(self, event_type: str, info: dict[str, Any] | None = None) -> None:
        """
        Handle tool stream events ("start", "delta", "stop") from the LLM during streaming.

        Called BEFORE tool execution so clients see tool calls immediately.
        """
        if not info:
            return
        tool_use_id = info.get("tool_use_id")
        if not tool_use_id:
            return

        call = self._by_use_id.get(tool_use_id)
        if event_type == "start":
            name = info.get("tool_name")
            # A resumed or retried request can reuse an ID while the previous
            # hosted call's terminal notification is still draining.
            if not name or (call is not None and not (call.stream and call.stream.terminal)):
                return
            server = info.get("server_name")
            if is_namespaced_name(name):
                server, name = get_server_name(name), get_resource_name(name)
            hosted = is_provider_hosted_tool(info)
            label = info.get("tool_display_name") if hosted else None
            title = build_tool_title(label or name, server_name=server)
            call, start = self._start_call(name, title, tool_use_id)
            stream = call.stream = _ToolStream(hosted)
            stream.task = asyncio.create_task(self._send_stream_updates(call, stream, start))
            return

        if call is None or call.stream is None or call.stream.closed:
            return
        stream = call.stream
        if event_type == "delta":
            chunk = info.get("chunk")
            if not chunk:
                return
            stream.pending.append(chunk)
            stream.chunks += 1
            # Compact calls go straight to the complete input on execution.
            if stream.chunks < 25:
                return
        elif event_type == "stop":
            stream.closed = True
            stream.pending.clear()
            if not stream.hosted:
                return
            # A synthesized start may precede the first item naming the remote server.
            server = info.get("server_name")
            label = info.get("tool_display_name")
            if server and label:
                call.title = build_tool_title(label, server_name=server)
            stream.success = hosted_tool_outcome(info) == "completed"
        else:
            return

        if stream.task is None or stream.task.done():
            stream.task = asyncio.create_task(self._send_stream_updates(call, stream))

    async def _send_stream_updates(
        self, call: _ToolCall, stream: _ToolStream, start: ToolCallStart | None = None
    ) -> None:
        try:
            if start is not None:
                await self._send(start, what="stream start", error_name="acp_tool_stream_error")

            while stream.pending and stream.chunks >= 25:
                update = self._tracker.append_stream_text(
                    external_id=call.tracker_id,
                    text="".join(stream.pending),
                    title=f"{call.title} (streaming: {stream.chunks})",
                )
                stream.pending.clear()
                await self._send(
                    update, what="stream delta", error_name="acp_tool_stream_delta_error"
                )

            if stream.terminal:
                await self.on_tool_complete(call.call_id, stream.success)
        except Exception as e:
            logger.error(
                f"Error creating stream notification: {e}",
                name="acp_tool_stream_error",
                exc_info=True,
            )

    def _convert_mcp_content_to_tool_content(
        self, content: list[MCPContentBlock] | None
    ) -> list[Any] | None:
        """Convert MCP content blocks to ACP tool call content, or None if nothing converts."""
        if not content:
            return None

        acp_content: list[Any] = []
        for block in content:
            try:
                converted = convert_mcp_content_to_acp(block)
            except Exception as e:
                logger.error(
                    f"Error converting content block {type(block).__name__}: {e}",
                    name="acp_content_conversion_error",
                    exc_info=True,
                )
                continue
            if converted is None:
                logger.warning(
                    f"Unknown content type: {type(block).__name__}",
                    name="acp_unknown_content_type",
                )
                continue
            acp_content.append(ContentToolCallContent(content=converted))

        return acp_content or None

    async def on_tool_start(
        self,
        tool_name: str,
        server_name: str,
        arguments: dict[str, Any] | None = None,
        tool_use_id: str | None = None,
    ) -> str:
        """Start (or upgrade a streamed) tool call notification; returns the ACP tool_call_id."""
        call = await self._pending_call(tool_use_id) if tool_use_id else None
        title = build_tool_title(tool_name=tool_name, server_name=server_name)
        if call is None:
            call, update = self._start_call(tool_name, title, tool_use_id, arguments)
        else:
            # Replace the streamed preview with the complete execution input.
            call.stream = None
            call.title = title
            call.arguments = arguments
            update = self._tracker.progress(
                external_id=call.tracker_id,
                title=title,
                kind=infer_tool_kind(tool_name, arguments),
                status="in_progress",
                raw_input=arguments,
                content=[],
            )

        await self._send(update, what="tool_call notification", error_name="acp_tool_call_error")
        return call.call_id

    async def on_tool_permission_denied(
        self,
        tool_name: str,
        server_name: str,
        tool_use_id: str | None,
        error: str | None = None,
    ) -> None:
        """Mark a denied tool call (any streamed notification) as failed for ACP clients."""
        if not tool_use_id:
            return

        call = await self._pending_call(tool_use_id)
        if call is not None:
            await self._finish_call(
                call,
                success=False,
                content=[ContentToolCallContent(content=TextContentBlock(text=error))]
                if error
                else None,
            )

    async def on_tool_progress(
        self,
        tool_call_id: str,
        progress: float,
        total: float | None = None,
        message: str | None = None,
    ) -> None:
        """Update the tool call title with progress and/or message."""
        call = self._by_call_id.get(tool_call_id)
        if call is None or call.finishing:
            logger.warning(
                f"Tool call {_display_tool_id(tool_call_id)} not found for progress update",
                name="acp_tool_progress_not_found",
            )
            return

        count = f"{progress:.0f}"
        if total is not None and total > 0:
            count += f"/{total:.0f}"
        # Agent tool titles already use brackets for their instance suffix.
        step = f"step {count}" if call.title.startswith("agent/") else f"[{count}]"
        title = f"{call.title} {step}"
        if message:
            title += f" - {message}"
        try:
            update = self._tracker.progress(
                external_id=call.tracker_id,
                status="in_progress",
                title=title,
            )
        except Exception as e:
            logger.error(
                f"Error creating progress update: {e}",
                name="acp_progress_creation_error",
                exc_info=True,
            )
            return

        await self._send(
            update, what="tool_call_update notification", error_name="acp_tool_progress_error"
        )

    async def on_tool_complete(
        self,
        tool_call_id: str,
        success: bool,
        content: list[MCPContentBlock] | None = None,
        error: str | None = None,
    ) -> None:
        """Send the final completed/failed update for a tool call and forget its state."""
        call = self._by_call_id.get(tool_call_id)
        if call is None:
            logger.warning(
                f"Tool call {_display_tool_id(tool_call_id)} not found for completion",
                name="acp_tool_complete_not_found",
            )
            return

        if error:
            content_blocks = [ContentToolCallContent(content=TextContentBlock(text=error))]
            raw_output = error
        elif content:
            content_blocks = self._convert_mcp_content_to_tool_content(content)
            # rawOutput carries just the text content for backward compatibility
            text_parts = [c.text for c in content if isinstance(c, TextContent)]
            raw_output = "\n".join(text_parts) if text_parts else None
        else:
            content_blocks = None
            raw_output = None

        # The tracker sends rawInput on progress updates only when explicitly given.
        await self._finish_call(
            call,
            success=success,
            title=call.title,
            content=content_blocks,
            raw_input=call.arguments,
            raw_output=raw_output,
        )

    async def _finish_call(self, call: _ToolCall, *, success: bool, **fields: Any) -> None:
        if call.finishing:
            return
        call.finishing = True
        try:
            update = self._tracker.progress(
                external_id=call.tracker_id,
                status="completed" if success else "failed",
                **fields,
            )
            await self._send(
                update,
                what="tool_call completion notification",
                error_name="acp_tool_complete_error",
            )
        except Exception as e:
            logger.error(
                f"Error creating completion update: {e}",
                name="acp_completion_creation_error",
                exc_info=True,
            )
        finally:
            self._forget_call(call)

    def pending_stream_updates(self) -> list[asyncio.Task[None]]:
        """Snapshot the session's active writers before releasing the prompt lock."""
        return [
            call.stream.task
            for call in self._by_call_id.values()
            if call.stream is not None
            and call.stream.task is not None
            and not call.stream.task.done()
        ]

    async def cleanup_session_tools(self, session_id: str) -> None:
        """Forget the session's calls and drain its pending notification writers."""
        writers = self.pending_stream_updates()
        for writer in writers:
            writer.cancel()
        for call in tuple(self._by_call_id.values()):
            self._forget_call(call)
        if writers:
            await asyncio.gather(*writers, return_exceptions=True)
