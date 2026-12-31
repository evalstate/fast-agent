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
from fast_agent.ui.tool_call_ids import format_tool_call_id

if TYPE_CHECKING:
    from acp import AgentSideConnection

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


class ACPToolProgressManager:
    """
    Manages tool call progress notifications for ACP clients.

    Implements the ToolExecutionHandler protocol to provide lifecycle hooks
    for tool execution. Sends sessionUpdate notifications to ACP clients as
    tools execute and report progress.

    Uses the SDK's ToolCallTracker for state management and notification generation.
    """

    def __init__(self, connection: AgentSideConnection, session_id: str) -> None:
        self._connection = connection
        self._session_id = session_id
        self._tracker = ToolCallTracker()
        # Persist tool_use_id → external_id for the full lifetime of a tool call.
        #
        # We use this to make streaming notifications and tool execution events converge
        # on the same ToolCallId even when events arrive out of order (e.g. a tool starts
        # executing before the model's stream metadata, or providers emit fallback
        # tool notifications).
        self._tool_use_id_to_external_id: dict[str, str] = {}
        self._external_id_to_tool_use_id: dict[str, str] = {}
        # Map ACP tool_call_id → external_id for reverse lookups
        self._tool_call_id_to_external_id: dict[str, str] = {}
        # Map tool_call_id → simple title (server/tool when applicable) for progress updates
        self._simple_titles: dict[str, str] = {}
        # Map tool_call_id → completion title for final updates.
        self._full_titles: dict[str, str] = {}
        # Persist tool call inputs across lifecycle updates.
        #
        # ACP ToolCallTracker does not automatically carry `rawInput` into later
        # tool_call_update notifications unless it is explicitly passed on each
        # progress() call. Keep the last known raw input so completion updates can
        # include it (ensures clients can always show Input, even if they missed
        # the early in_progress update).
        self._raw_inputs: dict[str, Any] = {}
        # Track tool_use_id that are currently streaming arguments/content.
        # This is intentionally separate from _tool_use_id_to_external_id so that
        # late/duplicate stream deltas do not mutate a tool call after execution begins.
        self._stream_tool_use_ids: dict[str, str] = {}  # tool_use_id → external_id
        self._stream_tasks: dict[str, asyncio.Task[None]] = {}  # tool_use_id → task
        self._stream_delta_tasks: set[asyncio.Task[None]] = set()
        self._stream_chunk_counts: dict[str, int] = {}  # tool_use_id → chunk count
        self._stream_base_titles: dict[str, str] = {}  # tool_use_id → base title
        self._lock = asyncio.Lock()

    def pending_stream_updates(self) -> list[asyncio.Task[None]]:
        """Snapshot the session's tool writers before releasing the prompt lock."""
        return [*self._stream_tasks.values(), *self._stream_delta_tasks]

    def _track_stream_task(self, tool_use_id: str, task: asyncio.Task[None]) -> None:
        self._stream_tasks[tool_use_id] = task
        task.add_done_callback(lambda completed: self._discard_stream_task(tool_use_id, completed))

    def _discard_stream_task(self, tool_use_id: str, task: asyncio.Task[None]) -> None:
        if self._stream_tasks.get(tool_use_id) is task:
            self._stream_tasks.pop(tool_use_id, None)

    def _link_tool_use(self, tool_use_id: str, external_id: str) -> None:
        self._tool_use_id_to_external_id[tool_use_id] = external_id
        self._external_id_to_tool_use_id[external_id] = tool_use_id

    def _remember_call(
        self, tool_call_id: str, external_id: str, title: str, raw_input: Any
    ) -> None:
        self._tool_call_id_to_external_id[tool_call_id] = external_id
        self._simple_titles[tool_call_id] = title
        self._full_titles[tool_call_id] = title
        self._raw_inputs[tool_call_id] = raw_input

    def _forget_tool_call_state(self, tool_call_id: str) -> None:
        self._tool_call_id_to_external_id.pop(tool_call_id, None)
        self._simple_titles.pop(tool_call_id, None)
        self._full_titles.pop(tool_call_id, None)
        self._raw_inputs.pop(tool_call_id, None)

    def _drop_stream_state(self, tool_use_id: str) -> None:
        self._stream_tool_use_ids.pop(tool_use_id, None)
        self._stream_chunk_counts.pop(tool_use_id, None)
        self._stream_base_titles.pop(tool_use_id, None)

    def _forget_call(
        self,
        external_id: str,
        tool_use_id: str | None = None,
        *,
        tool_call_id: str | None = None,
    ) -> None:
        """Drop tracker, id mappings and streaming state for a finished tool call.

        Callers that know the ACP ``tool_call_id`` should pass it to avoid a
        reverse scan of ``_tool_call_id_to_external_id``.
        """
        self._tracker.forget(external_id)
        if tool_call_id is not None:
            self._forget_tool_call_state(tool_call_id)
        else:
            for known_id, ext_id in list(self._tool_call_id_to_external_id.items()):
                if ext_id == external_id:
                    self._forget_tool_call_state(known_id)
        tool_use_id = self._external_id_to_tool_use_id.pop(external_id, None) or tool_use_id
        if tool_use_id:
            self._tool_use_id_to_external_id.pop(tool_use_id, None)
            self._drop_stream_state(tool_use_id)

    async def _await_stream_start_task(self, tool_use_id: str) -> None:
        task = self._stream_tasks.get(tool_use_id)
        if task is None or task.done():
            return
        try:
            # Cancelling a permission lookup or tool must not cancel the session's writer.
            await asyncio.shield(task)
        except Exception as e:
            logger.warning(
                f"Stream notification task failed: {e}",
                name="acp_stream_task_failed",
                tool_use_id=tool_use_id,
                exc_info=True,
            )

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
        # Wait for a pending stream notification so the toolCallId is available.
        await self._await_stream_start_task(tool_use_id)

        external_id = self._tool_use_id_to_external_id.get(tool_use_id)
        if external_id:
            async with self._lock:
                try:
                    return self._tracker.tool_call_model(external_id).tool_call_id
                except Exception:
                    pass
                for tool_call_id, ext_id in self._tool_call_id_to_external_id.items():
                    if ext_id == external_id:
                        return tool_call_id
        return None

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

        external_id = str(uuid.uuid4())
        self._link_tool_use(tool_use_id, external_id)
        title = build_tool_title(tool_name=tool_name, server_name=server_name)

        async with self._lock:
            tool_call_start = self._tracker.start(
                external_id=external_id,
                title=title,
                kind=infer_tool_kind(tool_name, arguments),
                status="pending",
                content=[],
                raw_input=arguments,
            )
            self._remember_call(tool_call_start.tool_call_id, external_id, title, arguments)

        await self._send(
            tool_call_start,
            what="tool_call notification",
            error_name="acp_tool_call_ensure_error",
        )
        return tool_call_start.tool_call_id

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

        if event_type == "start":
            tool_name = info.get("tool_name")
            # Dedupe: providers can emit fallback tool notifications or reconnections can
            # replay events; never create a second ToolCallStart for a tool_use_id.
            if not tool_name or tool_use_id in self._tool_use_id_to_external_id:
                return
            # Generate external_id SYNCHRONOUSLY to avoid race with delta events
            external_id = str(uuid.uuid4())
            self._link_tool_use(tool_use_id, external_id)
            self._stream_tool_use_ids[tool_use_id] = external_id
            task = asyncio.create_task(
                self._send_stream_start_notification(tool_name, tool_use_id, external_id)
            )
            # Keep the task so on_tool_start/get_tool_call_id_for_tool_use can await it.
            self._track_stream_task(tool_use_id, task)

        elif event_type == "delta":
            chunk = info.get("chunk")
            # Only accept deltas for tools that are actively streaming, so late/duplicate
            # deltas never mutate a tool call after execution has started. Delta tasks
            # must not replace the tracked stream-start task.
            if chunk and tool_use_id in self._stream_tool_use_ids:
                task = asyncio.create_task(self._send_stream_delta_notification(tool_use_id, chunk))
                self._stream_delta_tasks.add(task)
                task.add_done_callback(self._stream_delta_tasks.discard)

        elif event_type == "stop":
            self._stream_tool_use_ids.pop(tool_use_id, None)

    async def _send_stream_start_notification(
        self, tool_name: str, tool_use_id: str, external_id: str
    ) -> None:
        """Send early ACP notification when a tool stream starts (tool may be namespaced)."""
        try:
            if is_namespaced_name(tool_name):
                server_name = get_server_name(tool_name)
                base_tool_name = get_resource_name(tool_name)
            else:
                server_name = None
                base_tool_name = tool_name
            title = build_tool_title(tool_name=base_tool_name, server_name=server_name)

            async with self._lock:
                tool_call_start = self._tracker.start(
                    external_id=external_id,
                    title=title,
                    kind=infer_tool_kind(base_tool_name),
                    status="pending",
                    content=[],
                    raw_input=None,  # Don't have args yet
                )
                self._tool_call_id_to_external_id[tool_call_start.tool_call_id] = external_id
                self._stream_base_titles[tool_use_id] = title
                self._stream_chunk_counts[tool_use_id] = 0

            _attach_acp_meta(tool_call_start)
            await self._connection.session_update(
                session_id=self._session_id, update=tool_call_start
            )
        except Exception as e:
            logger.error(
                f"Error sending stream tool_call notification: {e}",
                name="acp_tool_stream_error",
                exc_info=True,
            )

    async def _send_stream_delta_notification(self, tool_use_id: str, chunk: str) -> None:
        """Accumulate a streamed argument chunk and update the title with the chunk count."""
        try:
            await self._await_stream_start_task(tool_use_id)
            async with self._lock:
                external_id = self._stream_tool_use_ids.get(tool_use_id)
                if not external_id:
                    return
                chunk_count = self._stream_chunk_counts.get(tool_use_id, 0) + 1
                self._stream_chunk_counts[tool_use_id] = chunk_count
                base_title = self._stream_base_titles.get(tool_use_id, "Tool")
                update = self._tracker.append_stream_text(
                    external_id=external_id,
                    text=chunk,
                    title=f"{base_title} (streaming: {chunk_count})",
                )

            # Only send notifications after 25 chunks to avoid UI noise for small calls
            if chunk_count < 25:
                return
            _attach_acp_meta(update)
            await self._connection.session_update(session_id=self._session_id, update=update)
        except Exception as e:
            logger.debug(
                f"Error sending stream delta notification: {e}",
                name="acp_tool_stream_delta_error",
                tool_use_id=tool_use_id,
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
        existing_external_id = None
        if tool_use_id:
            await self._await_stream_start_task(tool_use_id)
            async with self._lock:
                existing_external_id = self._tool_use_id_to_external_id.get(tool_use_id)

        kind = infer_tool_kind(tool_name, arguments)
        title = build_tool_title(tool_name=tool_name, server_name=server_name)

        async with self._lock:
            if existing_external_id:
                # Upgrade the streamed notification with full details; clear streaming
                # content since we now have the complete rawInput.
                tool_call_update = self._tracker.progress(
                    external_id=existing_external_id,
                    title=title,
                    kind=kind,
                    status="in_progress",
                    raw_input=arguments,
                    content=[],
                )
                tool_call_id = tool_call_update.tool_call_id
                self._remember_call(tool_call_id, existing_external_id, title, arguments)
                if tool_use_id:
                    self._drop_stream_state(tool_use_id)
            else:
                external_id = str(uuid.uuid4())
                if tool_use_id:
                    # Persist mapping so late/fallback stream notifications are deduped.
                    self._link_tool_use(tool_use_id, external_id)
                tool_call_update = self._tracker.start(
                    external_id=external_id,
                    title=title,
                    kind=kind,
                    status="pending",
                    content=[],
                    raw_input=arguments,
                )
                tool_call_id = tool_call_update.tool_call_id
                self._remember_call(tool_call_id, external_id, title, arguments)

        await self._send(
            tool_call_update, what="tool_call notification", error_name="acp_tool_call_error"
        )
        return tool_call_id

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

        await self._await_stream_start_task(tool_use_id)

        async with self._lock:
            external_id = self._tool_use_id_to_external_id.get(tool_use_id)
            if not external_id:
                return
            try:
                update_data = self._tracker.progress(
                    external_id=external_id,
                    status="failed",
                    content=[ContentToolCallContent(content=TextContentBlock(text=error))]
                    if error
                    else None,
                )
            except Exception as e:
                logger.error(
                    f"Error creating permission-denied update: {e}",
                    name="acp_permission_denied_update_error",
                    exc_info=True,
                )
                return

        try:
            await self._send(
                update_data,
                what="permission-denied notification",
                error_name="acp_permission_denied_notification_error",
            )
        finally:
            async with self._lock:
                self._forget_call(external_id, tool_use_id)

    async def on_tool_progress(
        self,
        tool_call_id: str,
        progress: float,
        total: float | None = None,
        message: str | None = None,
    ) -> None:
        """Update the tool call title with progress and/or message."""
        async with self._lock:
            external_id = self._tool_call_id_to_external_id.get(tool_call_id)
            if not external_id:
                logger.warning(
                    f"Tool call {_display_tool_id(tool_call_id)} not found for progress update",
                    name="acp_tool_progress_not_found",
                )
                return

            simple_title = self._simple_titles.get(tool_call_id, "Tool")
            title_parts = [simple_title]
            # Agent-as-tool titles (`agent/<name>`) already use `[i]` for the instance
            # suffix, so use "step N" instead of another easily confused bracketed counter.
            is_agent_task = simple_title.startswith("agent/")
            if total is not None and total > 0:
                if is_agent_task:
                    title_parts.append(f"step {progress:.0f}/{total:.0f}")
                else:
                    title_parts.append(f"[{progress:.0f}/{total:.0f}]")
            elif is_agent_task:
                title_parts.append(f"step {progress:.0f}")
            else:
                title_parts.append(f"[{progress:.0f}]")
            if message:
                title_parts.append(f"- {message}")

            # No content: the title now shows the progress message.
            try:
                update_data = self._tracker.progress(
                    external_id=external_id,
                    status="in_progress",
                    title=" ".join(title_parts),
                )
            except Exception as e:
                logger.error(
                    f"Error creating progress update: {e}",
                    name="acp_progress_creation_error",
                    exc_info=True,
                )
                return

        await self._send(
            update_data,
            what="tool_call_update notification",
            error_name="acp_tool_progress_error",
        )

    async def on_tool_complete(
        self,
        tool_call_id: str,
        success: bool,
        content: list[MCPContentBlock] | None = None,
        error: str | None = None,
    ) -> None:
        """Send the final completed/failed update for a tool call and forget its state."""
        async with self._lock:
            external_id = self._tool_call_id_to_external_id.get(tool_call_id)
            if not external_id:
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

        try:
            async with self._lock:
                update_data = self._tracker.progress(
                    external_id=external_id,
                    status="completed" if success else "failed",
                    title=self._full_titles.get(tool_call_id),
                    content=content_blocks,
                    raw_output=raw_output,
                    raw_input=self._raw_inputs.get(tool_call_id),
                )
        except Exception as e:
            logger.error(
                f"Error creating completion update: {e}",
                name="acp_completion_creation_error",
                exc_info=True,
            )
            return

        try:
            await self._send(
                update_data,
                what="tool_call completion notification",
                error_name="acp_tool_complete_error",
            )
        finally:
            async with self._lock:
                self._forget_call(external_id, tool_call_id=tool_call_id)

    async def cleanup_session_tools(self, session_id: str) -> None:
        """Forget all tracked tool calls and cancel pending stream tasks for a session."""
        async with self._lock:
            stream_tasks = self.pending_stream_updates()
            for task in stream_tasks:
                if not task.done():
                    task.cancel()
            self._stream_tasks.clear()
            self._stream_delta_tasks.clear()
            # The SDK tracker doesn't maintain session associations; forget every
            # external id we started (each tracker.start() records its tool_call_id).
            tracked_external_ids = {
                *self._tool_call_id_to_external_id.values(),
                *self._tool_use_id_to_external_id.values(),
                *self._stream_tool_use_ids.values(),
            }
            for external_id in tracked_external_ids:
                self._tracker.forget(external_id)
            for mapping in (
                self._tool_call_id_to_external_id,
                self._simple_titles,
                self._full_titles,
                self._raw_inputs,
                self._tool_use_id_to_external_id,
                self._external_id_to_tool_use_id,
                self._stream_tool_use_ids,
                self._stream_chunk_counts,
                self._stream_base_titles,
            ):
                mapping.clear()

        if stream_tasks:
            await asyncio.gather(*stream_tasks, return_exceptions=True)
