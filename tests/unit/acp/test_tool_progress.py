"""
Unit tests for ACPToolProgressManager chunking behavior.

Tests for:
- Basic stream event handling (start/delta)
- Chunk streaming without race conditions
"""

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import pytest_asyncio
from acp.schema import AllowedOutcome, RequestPermissionResponse, ToolCallUpdate
from mcp_types import Annotations, ResourceLink, TextContent

from fast_agent.acp.tool_call_context import acp_tool_call_context
from fast_agent.acp.tool_permission_adapter import ACPToolPermissionAdapter
from fast_agent.acp.tool_progress import ACPToolProgressManager
from fast_agent.constants import MCP_EVENTS_BLOCK_META


@pytest_asyncio.fixture(autouse=True)
async def cleanup_logging():
    yield
    from fast_agent.core.logging.logger import LoggingConfig
    from fast_agent.core.logging.transport import AsyncEventBus

    await LoggingConfig.shutdown()
    bus = AsyncEventBus._instance
    if bus is not None:
        bus_task = getattr(bus, "_task", None)
        await bus.stop()
        # bus.stop() is best-effort (it may swallow cancellation/timeouts). Ensure
        # the underlying processing task is fully awaited so pytest doesn't warn.
        if bus_task is not None and hasattr(bus_task, "done") and not bus_task.done():
            bus_task.cancel()
            await asyncio.gather(bus_task, return_exceptions=True)
    AsyncEventBus.reset()
    pending = []
    for task in asyncio.all_tasks():
        if task is asyncio.current_task():
            continue
        qn = getattr(task.get_coro(), "__qualname__", "")
        if "AsyncEventBus._process_events" in qn and not task.done():
            pending.append(task)
    for task in pending:
        task.cancel()
    if pending:
        await asyncio.sleep(0)
        await asyncio.gather(*pending, return_exceptions=True)


# =============================================================================
# Test Doubles
# =============================================================================


class FakeAgentSideConnection:
    """
    Test double for AgentSideConnection that captures session_update notifications.

    No mocking - this is a real class designed for testing.
    Uses SDK 0.7.0 kwargs-style signature.
    """

    def __init__(self):
        self.notifications: list[Any] = []

    async def session_update(
        self,
        session_id: str = "",
        update: Any = None,
        **kwargs: Any,
    ) -> None:
        """Capture notifications for assertions (SDK 0.7.0 kwargs style)."""
        # Store the update directly for easier test assertions
        self.notifications.append(update)


class DelayedAgentSideConnection(FakeAgentSideConnection):
    def __init__(self) -> None:
        super().__init__()
        self.release = asyncio.Event()

    async def session_update(
        self,
        session_id: str = "",
        update: Any = None,
        **kwargs: Any,
    ) -> None:
        await self.release.wait()
        await super().session_update(session_id=session_id, update=update, **kwargs)


# =============================================================================
# Tests for ACPToolProgressManager
# =============================================================================


class TestACPToolProgressManager:
    """Tests for stream event handling and chunking behavior."""

    @pytest.mark.asyncio
    async def test_start_event_sends_notification(self) -> None:
        """Start event should send a tool_call notification with status=pending."""
        connection = FakeAgentSideConnection()
        manager = ACPToolProgressManager(connection, "test-session")

        # Send start event
        manager.handle_tool_stream_event(
            "start",
            {
                "tool_name": "server__read_file",
                "tool_use_id": "use-123",
            },
        )

        # Wait for async task to complete
        await asyncio.sleep(0.1)

        # Should have sent one notification
        assert len(connection.notifications) == 1
        notification = connection.notifications[0]

        # Verify it's a tool_call with pending status
        assert notification.sessionUpdate == "tool_call"
        assert notification.status == "pending"
        assert notification.content == []

    @pytest.mark.asyncio
    async def test_on_tool_start_keeps_args_in_raw_input_not_title(self) -> None:
        """Tool start should keep payload details in rawInput, not duplicate them in title."""
        connection = FakeAgentSideConnection()
        manager = ACPToolProgressManager(connection, "test-session")

        arguments = {
            "prompt": "lion",
            "quality": "low",
            "tool_result": "image",
        }

        await manager.on_tool_start(
            tool_name="openai-images-generate",
            server_name="media-gen",
            arguments=arguments,
        )

        assert len(connection.notifications) == 1
        notification = connection.notifications[0]
        assert notification.sessionUpdate == "tool_call"
        assert notification.title == "media-gen/openai-images-generate"
        assert "prompt=lion" not in notification.title
        assert "tool_result=image" not in notification.title
        assert notification.rawInput == arguments
        assert notification.content == []

    @pytest.mark.asyncio
    async def test_on_tool_start_omits_builtin_server_name(self) -> None:
        """Built-in ACP tools should not display the server name in titles."""
        connection = FakeAgentSideConnection()
        manager = ACPToolProgressManager(connection, "test-session")

        await manager.on_tool_start(
            tool_name="execute",
            server_name="acp_terminal",
            arguments={"command": "ls"},
        )

        assert len(connection.notifications) == 1
        notification = connection.notifications[0]
        assert notification.sessionUpdate == "tool_call"
        assert notification.title.startswith("execute")
        assert "acp_terminal" not in notification.title

    @pytest.mark.asyncio
    async def test_on_tool_start_does_not_emit_empty_meta(self) -> None:
        """When no contextual meta is set, `_meta` should not be serialized."""
        connection = FakeAgentSideConnection()
        manager = ACPToolProgressManager(connection, "test-session")

        await manager.on_tool_start(
            tool_name="list_chats",
            server_name="tg-ro",
            arguments={"chat_type": "group"},
        )

        assert len(connection.notifications) == 1
        notification = connection.notifications[0]
        assert getattr(notification, "field_meta", None) is None
        payload = notification.model_dump(by_alias=True, exclude_none=True)
        assert "_meta" not in payload

    @pytest.mark.asyncio
    async def test_on_tool_start_attaches_meta_from_context(self) -> None:
        """Tool calls should include contextual `_meta` for client-side grouping."""
        connection = FakeAgentSideConnection()
        manager = ACPToolProgressManager(connection, "test-session")

        with acp_tool_call_context(
            parent_tool_call_id="parent-abc",
        ):
            await manager.on_tool_start(
                tool_name="list_chats",
                server_name="tg-ro",
                arguments={"chat_type": "group"},
            )

        assert len(connection.notifications) == 1
        notification = connection.notifications[0]
        meta = getattr(notification, "field_meta", None)
        assert meta is not None
        assert meta.get("parentToolCallId") == "parent-abc"

    @pytest.mark.asyncio
    async def test_on_tool_progress_drops_self_parent_link(self) -> None:
        """When parentToolCallId equals toolCallId, omit it to avoid self edges."""
        connection = FakeAgentSideConnection()
        manager = ACPToolProgressManager(connection, "test-session")

        await manager.on_tool_start(
            tool_name="list_chats",
            server_name="tg-ro",
            arguments={"chat_type": "group"},
        )
        assert len(connection.notifications) == 1
        tool_call_id = connection.notifications[0].tool_call_id

        with acp_tool_call_context(
            parent_tool_call_id=tool_call_id,
        ):
            await manager.on_tool_progress(
                tool_call_id=tool_call_id,
                progress=1,
                total=2,
                message="tick",
            )

        assert len(connection.notifications) == 2
        progress_update = connection.notifications[1]
        meta = getattr(progress_update, "field_meta", None)
        # With only `parentToolCallId` in contextual meta, the manager drops self-parent links,
        # so the resulting update carries no `_meta`.
        assert meta is None or "parentToolCallId" not in meta
        payload = progress_update.model_dump(by_alias=True, exclude_none=True)
        assert "_meta" not in payload

    @pytest.mark.asyncio
    async def test_on_tool_complete_keeps_raw_input_for_clients(self) -> None:
        """Completion updates should include rawInput so clients can show INPUT reliably."""
        connection = FakeAgentSideConnection()
        manager = ACPToolProgressManager(connection, "test-session")

        arguments = {"chat_id": "-1001", "message": "hello"}
        tool_call_id = await manager.on_tool_start(
            tool_name="send_bot_message",
            server_name="tgbot",
            arguments=arguments,
        )

        await manager.on_tool_complete(
            tool_call_id=tool_call_id,
            success=True,
            content=None,
            error=None,
        )

        assert len(connection.notifications) == 2
        complete = connection.notifications[1]
        assert complete.sessionUpdate == "tool_call_update"
        assert complete.status == "completed"
        assert complete.title == "tgbot/send_bot_message"
        assert complete.rawInput == arguments

    @pytest.mark.asyncio
    async def test_completion_releases_only_the_finished_call(self) -> None:
        connection = FakeAgentSideConnection()
        manager = ACPToolProgressManager(connection, "test-session")
        old = await manager.on_tool_start("read_file", "fs", {"path": "a"}, "use-1")
        other = await manager.on_tool_start("read_file", "fs", {"path": "b"}, "use-2")

        await manager.on_tool_complete(old, success=True)
        assert await manager.get_tool_call_id_for_tool_use("use-1") is None
        assert await manager.get_tool_call_id_for_tool_use("use-2") == other
        await manager.on_tool_progress(old, 50)
        await manager.on_tool_complete(old, success=False)
        assert [event.status for event in connection.notifications] == [
            "pending",
            "pending",
            "completed",
        ]

    @pytest.mark.asyncio
    async def test_cleanup_session_tools_forgets_tracked_calls(self) -> None:
        connection = FakeAgentSideConnection()
        manager = ACPToolProgressManager(connection, "test-session")
        old = await manager.on_tool_start("read_file", "fs", tool_use_id="use-1")
        anonymous = await manager.on_tool_start("list", "fs")

        await manager.cleanup_session_tools("test-session")
        assert await manager.get_tool_call_id_for_tool_use("use-1") is None
        await manager.on_tool_complete(old, success=True)
        await manager.on_tool_complete(anonymous, success=False)
        assert len(connection.notifications) == 2
        new = await manager.ensure_tool_call_exists("use-1", "read_file", "fs")
        assert new != old

    @pytest.mark.asyncio
    async def test_permission_denied_clears_ensured_tool_call_state(self) -> None:
        connection = FakeAgentSideConnection()
        manager = ACPToolProgressManager(connection, "test-session")
        denied = await manager.ensure_tool_call_exists(
            "use-a",
            "write_text_file",
            "filesystem",
            {"path": "/tmp/secret.txt", "content": "replace me"},
        )
        await manager.on_tool_permission_denied("write_text_file", "filesystem", "use-a", "denied")
        assert await manager.get_tool_call_id_for_tool_use("use-a") is None
        new = await manager.ensure_tool_call_exists("use-a", "list", "filesystem")
        assert new != denied
        await manager.on_tool_complete(new, success=True)
        start, failure, retry, finish = connection.notifications
        assert start.tool_call_id == failure.tool_call_id == denied
        assert failure.status == "failed"
        assert failure.content[0].content.text == "denied"
        assert retry.tool_call_id == finish.tool_call_id == new
        assert retry.rawInput is finish.rawInput is None

    @pytest.mark.asyncio
    async def test_cancelled_permission_lookup_does_not_cancel_stream_start(self) -> None:
        connection = DelayedAgentSideConnection()
        manager = ACPToolProgressManager(connection, "test-session")
        payload = {"tool_name": "read_file", "tool_use_id": "use-a"}
        manager.handle_tool_stream_event("start", payload)
        lookup = asyncio.create_task(manager.get_tool_call_id_for_tool_use("use-a"))
        await asyncio.sleep(0)
        lookup.cancel()
        with pytest.raises(asyncio.CancelledError):
            await lookup

        manager.handle_tool_stream_event("stop", payload)
        connection.release.set()
        pending = await manager.ensure_tool_call_exists("use-a", "read_file", "filesystem")
        executing = await manager.on_tool_start("read_file", "filesystem", {"path": "a"}, "use-a")
        await manager.on_tool_complete(executing, success=True)
        assert pending == executing
        assert {event.tool_call_id for event in connection.notifications} == {pending}
        assert [event.status for event in connection.notifications] == [
            "pending",
            "in_progress",
            "completed",
        ]

    @pytest.mark.asyncio
    async def test_prompt_drain_preserves_terminal_send_when_awaiting_tool_is_cancelled(
        self,
    ) -> None:
        connection = DelayedAgentSideConnection()
        connection.release.set()
        manager = ACPToolProgressManager(connection, "test-session")
        call_id = await manager.on_tool_start("bash", "local_shell", tool_use_id="bash-1")
        connection.release.clear()

        completion = asyncio.create_task(manager.on_tool_complete(call_id, success=True))
        await asyncio.sleep(0)
        completion.cancel()
        with pytest.raises(asyncio.CancelledError):
            await completion

        connection.release.set()
        await manager.finish_turn(manager.pending_stream_updates())

        assert [(update.tool_call_id, update.status) for update in connection.notifications] == [
            (call_id, "pending"),
            (call_id, "completed"),
        ]

    @pytest.mark.asyncio
    async def test_live_tool_result_omits_non_user_content_in_both_output_fields(self) -> None:
        connection = FakeAgentSideConnection()
        manager = ACPToolProgressManager(connection, "test-session")
        call_id = await manager.on_tool_start("fetch", "docs")
        await manager.on_tool_complete(
            call_id,
            success=True,
            content=[
                TextContent(type="text", text="public"),
                TextContent(
                    type="text", text="internal", annotations=Annotations(audience=["assistant"])
                ),
                TextContent(type="text", text="generated", meta={MCP_EVENTS_BLOCK_META: {}}),
            ],
        )
        result = connection.notifications[-1]
        assert result.raw_input is None
        assert result.raw_output == "public"
        assert [block.content.text for block in result.content] == ["public"]

    @pytest.mark.asyncio
    async def test_on_tool_complete_preserves_resource_link_metadata(self) -> None:
        """Completion conversion should use the shared MCP-to-ACP content mapping."""
        connection = FakeAgentSideConnection()
        manager = ACPToolProgressManager(connection, "test-session")
        tool_call_id = await manager.on_tool_start(
            tool_name="fetch_resource",
            server_name="filesystem",
        )

        await manager.on_tool_complete(
            tool_call_id=tool_call_id,
            success=True,
            content=[
                ResourceLink(
                    type="resource_link",
                    name="Spec",
                    uri="file:///tmp/spec.md",
                    mime_type="text/markdown",
                    size=123,
                    description="Design spec",
                    title="Spec title",
                )
            ],
            error=None,
        )

        complete = connection.notifications[1]
        resource = complete.content[0].content
        assert resource.name == "Spec"
        assert resource.uri == "file:///tmp/spec.md"
        assert resource.mime_type == "text/markdown"
        assert resource.size == 123
        assert resource.description == "Design spec"
        assert resource.title == "Spec title"

    @pytest.mark.asyncio
    async def test_delta_events_only_notify_after_threshold(self) -> None:
        """Delta notifications are only sent after 25 chunks to reduce UI noise."""
        connection = FakeAgentSideConnection()
        manager = ACPToolProgressManager(connection, "test-session")

        # Send start
        manager.handle_tool_stream_event(
            "start",
            {
                "tool_name": "server__read_file",
                "tool_use_id": "use-123",
            },
        )

        # Send 24 deltas - should NOT trigger notifications
        for i in range(24):
            manager.handle_tool_stream_event(
                "delta",
                {
                    "tool_use_id": "use-123",
                    "chunk": f"chunk{i}",
                },
            )

        await asyncio.sleep(0.1)

        # Should only have start notification (no delta notifications yet)
        assert len(connection.notifications) == 1

        # Send 25th chunk - should trigger notification
        manager.handle_tool_stream_event(
            "delta",
            {
                "tool_use_id": "use-123",
                "chunk": "chunk24",
            },
        )

        await asyncio.sleep(0.1)

        # Now should have start + 1 delta notification
        assert len(connection.notifications) == 2

        delta_notification = connection.notifications[1]
        assert delta_notification.sessionUpdate == "tool_call_update"
        assert "(streaming: 25)" in delta_notification.title

        # rawInput should NOT be set during streaming
        assert delta_notification.rawInput is None

    @pytest.mark.asyncio
    async def test_delta_chunks_accumulate_correctly(self) -> None:
        """Multiple delta events should accumulate into a single content block."""
        connection = FakeAgentSideConnection()
        manager = ACPToolProgressManager(connection, "test-session")

        # Send start then multiple deltas (need 25+ to trigger notifications)
        manager.handle_tool_stream_event(
            "start",
            {
                "tool_name": "server__read_file",
                "tool_use_id": "use-123",
            },
        )

        # Send 25 chunks to reach notification threshold
        for i in range(25):
            manager.handle_tool_stream_event(
                "delta",
                {
                    "tool_use_id": "use-123",
                    "chunk": f"chunk{i}_",
                },
            )

        # Wait for async tasks to complete
        await asyncio.sleep(0.1)

        # Should have start + 1 delta notification (at chunk 25)
        assert len(connection.notifications) == 2

        # Delta notification should have accumulated content from all chunks
        delta_notification = connection.notifications[1]
        expected_content = "".join(f"chunk{i}_" for i in range(25))
        assert delta_notification.content[0].content.text == expected_content

        # Title should show 25 chunks
        assert "(streaming: 25)" in delta_notification.title

    @pytest.mark.asyncio
    async def test_delta_before_start_is_dropped(self) -> None:
        """Delta event without prior start should be dropped (no notification)."""
        connection = FakeAgentSideConnection()
        manager = ACPToolProgressManager(connection, "test-session")

        # Send delta without start
        manager.handle_tool_stream_event(
            "delta",
            {
                "tool_use_id": "use-123",
                "chunk": '{"path": "/tmp',
            },
        )

        # Wait for async task
        await asyncio.sleep(0.1)

        # No notifications should be sent
        assert len(connection.notifications) == 0

    @pytest.mark.asyncio
    async def test_immediate_deltas_wait_for_delayed_stream_start(self) -> None:
        connection = DelayedAgentSideConnection()
        manager = ACPToolProgressManager(connection, "test-session")

        manager.handle_tool_stream_event(
            "start",
            {
                "tool_name": "server__read_file",
                "tool_use_id": "use-123",
            },
        )

        for i in range(25):
            manager.handle_tool_stream_event(
                "delta",
                {
                    "tool_use_id": "use-123",
                    "chunk": f"chunk{i}_",
                },
            )

        await asyncio.sleep(0)
        assert connection.notifications == []

        connection.release.set()
        await asyncio.sleep(0.1)

        assert len(connection.notifications) == 2
        delta_notification = connection.notifications[1]
        assert delta_notification.sessionUpdate == "tool_call_update"
        assert delta_notification.content[0].content.text == "".join(
            f"chunk{i}_" for i in range(25)
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("hosted", [False, True])
    async def test_cleanup_cancels_delayed_notifications(self, hosted: bool) -> None:
        connection = DelayedAgentSideConnection()
        manager = ACPToolProgressManager(connection, "test-session")
        payload = {"tool_name": "read_file", "tool_use_id": "use-123", "provider_hosted": hosted}
        manager.handle_tool_stream_event("start", payload)
        await asyncio.sleep(0)
        manager.handle_tool_stream_event("stop", payload)
        await manager.cleanup_session_tools("test-session")
        connection.release.set()
        await asyncio.sleep(0)

        assert await manager.get_tool_call_id_for_tool_use("use-123") is None
        assert connection.notifications == []

    @pytest.mark.asyncio
    async def test_multiple_tools_tracked_independently(self) -> None:
        connection = FakeAgentSideConnection()
        manager = ACPToolProgressManager(connection, "test-session")
        for name in ("a", "b"):
            manager.handle_tool_stream_event("start", {"tool_name": name, "tool_use_id": name})
        for _ in range(25):
            for name in ("a", "b"):
                manager.handle_tool_stream_event("delta", {"tool_use_id": name, "chunk": name})

        ids = [await manager.get_tool_call_id_for_tool_use(name) for name in ("a", "b")]
        assert ids[0] != ids[1]
        for name, call_id in zip(("a", "b"), ids, strict=True):
            start, update = [n for n in connection.notifications if n.tool_call_id == call_id]
            assert start.title == name
            assert update.content[0].content.text == name * 25

    @pytest.mark.asyncio
    async def test_parallel_tools_full_lifecycle(self) -> None:
        """
        Full lifecycle test for parallel tool calls:
        stream start → on_tool_start → on_tool_complete

        This verifies that BOTH tools receive completion notifications,
        not just one (the bug that was fixed).
        """
        connection = FakeAgentSideConnection()
        manager = ACPToolProgressManager(connection, "test-session")

        # 1. Stream start for both tools (simulating parallel tool calls from LLM)
        manager.handle_tool_stream_event(
            "start",
            {
                "tool_name": "server__tool_a",
                "tool_use_id": "use-a",
            },
        )
        manager.handle_tool_stream_event(
            "start",
            {
                "tool_name": "server__tool_b",
                "tool_use_id": "use-b",
            },
        )

        # Wait for stream start notifications
        await asyncio.sleep(0.1)

        # Should have 2 start notifications
        assert len(connection.notifications) == 2

        # 2. on_tool_start for both tools (when execution begins)
        tool_call_id_a = await manager.on_tool_start(
            tool_name="tool_a",
            server_name="server",
            arguments={"path": "/file_a.txt"},
            tool_use_id="use-a",
        )
        tool_call_id_b = await manager.on_tool_start(
            tool_name="tool_b",
            server_name="server",
            arguments={"path": "/file_b.txt"},
            tool_use_id="use-b",
        )

        # Both should have different tool_call_ids
        assert tool_call_id_a != tool_call_id_b

        # Should have 2 more notifications (in_progress updates)
        assert len(connection.notifications) == 4

        # 3. on_tool_complete for both tools
        await manager.on_tool_complete(
            tool_call_id=tool_call_id_a,
            success=True,
            content=None,
        )
        await manager.on_tool_complete(
            tool_call_id=tool_call_id_b,
            success=True,
            content=None,
        )

        # Should have 2 more notifications (completed updates)
        # Total: 2 starts + 2 in_progress + 2 completed = 6
        assert len(connection.notifications) == 6

        # Verify both completion notifications were sent
        completion_notifications = [
            n for n in connection.notifications if hasattr(n, "status") and n.status == "completed"
        ]
        assert len(completion_notifications) == 2

        assert await manager.get_tool_call_id_for_tool_use("use-a") is None
        assert await manager.get_tool_call_id_for_tool_use("use-b") is None

    @pytest.mark.asyncio
    async def test_stream_start_then_on_tool_start_updates_same_tool_call_id(self) -> None:
        """
        If the LLM emits tool stream metadata first, on_tool_start must update
        the same ACP toolCallId (no duplicate tool cards in the client).
        """
        connection = FakeAgentSideConnection()
        manager = ACPToolProgressManager(connection, "test-session")

        manager.handle_tool_stream_event(
            "start",
            {
                "tool_name": "server__tool_a",
                "tool_use_id": "use-a",
            },
        )

        await asyncio.sleep(0.1)
        assert len(connection.notifications) == 1
        stream_start = connection.notifications[0]
        assert stream_start.sessionUpdate == "tool_call"

        tool_call_id = await manager.on_tool_start(
            tool_name="tool_a",
            server_name="server",
            arguments={"path": "/tmp/a.txt"},
            tool_use_id="use-a",
        )

        # A single call should be updated (tool_call_update), not duplicated.
        assert tool_call_id == stream_start.tool_call_id
        assert len(connection.notifications) == 2
        assert connection.notifications[1].sessionUpdate == "tool_call_update"

    @pytest.mark.asyncio
    async def test_on_tool_start_before_stream_start_dedups_late_stream_start(self) -> None:
        """
        If tool execution starts before (or without) tool stream metadata,
        a late stream start event must not create a second ToolCallStart.
        """
        connection = FakeAgentSideConnection()
        manager = ACPToolProgressManager(connection, "test-session")

        _ = await manager.on_tool_start(
            tool_name="tool_a",
            server_name="server",
            arguments={"path": "/tmp/a.txt"},
            tool_use_id="use-a",
        )

        assert len(connection.notifications) == 1
        assert connection.notifications[0].sessionUpdate == "tool_call"

        manager.handle_tool_stream_event(
            "start",
            {
                "tool_name": "server__tool_a",
                "tool_use_id": "use-a",
            },
        )

        await asyncio.sleep(0.1)
        # Still only one notification: no duplicate start card.
        assert len(connection.notifications) == 1

    @pytest.mark.asyncio
    async def test_duplicate_stream_start_events_are_deduped(self) -> None:
        """Duplicate stream start events for the same tool_use_id should be ignored."""
        connection = FakeAgentSideConnection()
        manager = ACPToolProgressManager(connection, "test-session")

        manager.handle_tool_stream_event(
            "start",
            {
                "tool_name": "server__tool_a",
                "tool_use_id": "use-a",
            },
        )
        manager.handle_tool_stream_event(
            "start",
            {
                "tool_name": "server__tool_a",
                "tool_use_id": "use-a",
            },
        )

        await asyncio.sleep(0.1)
        assert len(connection.notifications) == 1

    @pytest.mark.asyncio
    async def test_progress_updates_title_with_progress_and_total(self) -> None:
        """Progress updates should include progress/total in title when total is provided."""
        connection = FakeAgentSideConnection()
        manager = ACPToolProgressManager(connection, "test-session")

        # Start a tool without streaming
        tool_call_id = await manager.on_tool_start(
            tool_name="download_file",
            server_name="server",
            arguments={"url": "http://example.com/file.zip"},
        )

        # Send progress update with progress and total
        await manager.on_tool_progress(
            tool_call_id=tool_call_id,
            progress=50,
            total=100,
            message="Downloading...",
        )

        # Should have 2 notifications: start + progress
        assert len(connection.notifications) == 2

        progress_notification = connection.notifications[1]
        assert "[50/100]" in progress_notification.title
        assert "Downloading..." in progress_notification.title
        # Progress updates use simple title (no args) for cleaner display
        assert progress_notification.title == "server/download_file [50/100] - Downloading..."

    @pytest.mark.asyncio
    async def test_progress_updates_title_with_progress_only(self) -> None:
        """Progress updates should show progress value when no total is provided."""
        connection = FakeAgentSideConnection()
        manager = ACPToolProgressManager(connection, "test-session")

        # Start a tool
        tool_call_id = await manager.on_tool_start(
            tool_name="process_data",
            server_name="server",
            arguments={"input": "data.csv"},
        )

        # Send progress update with message but no total
        await manager.on_tool_progress(
            tool_call_id=tool_call_id,
            progress=10,
            total=None,
            message="Processing rows...",
        )

        # Should have 2 notifications
        assert len(connection.notifications) == 2

        progress_notification = connection.notifications[1]
        # Should have progress value and message, using simple title (no args)
        assert progress_notification.title == "server/process_data [10] - Processing rows..."

    @pytest.mark.asyncio
    async def test_progress_title_uses_simple_format(self) -> None:
        """Progress updates should use simple title (no args) for cleaner display."""
        connection = FakeAgentSideConnection()
        manager = ACPToolProgressManager(connection, "test-session")

        # Start a tool with arguments
        tool_call_id = await manager.on_tool_start(
            tool_name="read_file",
            server_name="filesystem",
            arguments={"path": "/tmp/large_file.txt"},
        )

        # Verify start notification uses the same simple title as progress.
        start_notification = connection.notifications[0]
        assert start_notification.title == "filesystem/read_file"

        # Send multiple progress updates
        await manager.on_tool_progress(
            tool_call_id=tool_call_id,
            progress=25,
            total=100,
            message="Reading...",
        )
        await manager.on_tool_progress(
            tool_call_id=tool_call_id,
            progress=75,
            total=100,
            message="Almost done...",
        )

        # Check the last progress notification - should use simple title (no args)
        last_progress = connection.notifications[-1]
        # Simple title without args for cleaner progress display
        assert last_progress.title == "filesystem/read_file [75/100] - Almost done..."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status, expected",
    [
        ("completed", "completed"),
        ("failed", "failed"),
        ("cancelled", "failed"),
        ("incomplete", "failed"),
    ],
)
async def test_provider_search_finishes_after_delayed_start(status: str, expected: str) -> None:
    connection = DelayedAgentSideConnection()
    manager = ACPToolProgressManager(connection, "test")
    payload = {
        "tool_name": "web_search",
        "tool_use_id": "search",
        "presentation_family": "web_search",
        "tool_display_name": "Searching the web",
    }
    manager.handle_tool_stream_event("start", payload)
    manager.handle_tool_stream_event("stop", {**payload, "status": status})
    connection.release.set()
    assert await manager.get_tool_call_id_for_tool_use("search") is None
    start, finish = connection.notifications
    assert start.tool_call_id == finish.tool_call_id
    assert start.title == finish.title == "Searching the web"
    assert start.kind == "search"
    assert finish.status == expected


@pytest.mark.asyncio
async def test_cancelled_hosted_call_can_be_reissued_before_notifications_drain() -> None:
    connection = DelayedAgentSideConnection()
    manager = ACPToolProgressManager(connection, "test")
    payload = {"tool_name": "web_search", "tool_use_id": "a", "provider_hosted": True}
    manager.handle_tool_stream_event("start", payload)
    manager.handle_tool_stream_event("stop", {**payload, "status": "cancelled"})
    manager.handle_tool_stream_event("start", payload)
    manager.handle_tool_stream_event("stop", payload)
    connection.release.set()
    assert await manager.get_tool_call_id_for_tool_use("a") is None

    first, cancelled, second, completed = connection.notifications
    assert first.tool_call_id == cancelled.tool_call_id
    assert second.tool_call_id == completed.tool_call_id != first.tool_call_id
    assert (cancelled.status, completed.status) == ("failed", "completed")


@pytest.mark.asyncio
async def test_local_web_search_stop_waits_for_execution() -> None:
    connection = FakeAgentSideConnection()
    manager = ACPToolProgressManager(connection, "test")
    payload = {"tool_name": "web_search", "tool_use_id": "local"}
    manager.handle_tool_stream_event("start", payload)
    manager.handle_tool_stream_event("stop", payload)
    call_id = await manager.get_tool_call_id_for_tool_use("local")
    assert call_id is not None
    assert [event.status for event in connection.notifications] == ["pending"]
    assert await manager.on_tool_start("web_search", "tools", {"q": "here"}, "local") == call_id
    await manager.on_tool_complete(call_id, True)
    assert [event.status for event in connection.notifications] == [
        "pending",
        "in_progress",
        "completed",
    ]
    assert {event.tool_call_id for event in connection.notifications} == {call_id}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra", [{"presentation_family": "remote_tool"}, {"provider_hosted": True}]
)
async def test_provider_execution_closes_when_stream_stops(extra: dict[str, Any]) -> None:
    connection = FakeAgentSideConnection()
    manager = ACPToolProgressManager(connection, "test")
    payload = {"tool_name": "read_url", "tool_use_id": "hosted", **extra}
    manager.handle_tool_stream_event("start", payload)
    assert await manager.get_tool_call_id_for_tool_use("hosted") is not None
    manager.handle_tool_stream_event("stop", payload)
    manager.handle_tool_stream_event("stop", payload)
    assert await manager.get_tool_call_id_for_tool_use("hosted") is None
    assert [event.status for event in connection.notifications] == ["pending", "completed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True])
async def test_parallel_child_calls_can_reuse_provider_id(streamed: bool, tmp_path: Path) -> None:
    class PermissionConnection(FakeAgentSideConnection):
        def __init__(self) -> None:
            super().__init__()
            self.requests: dict[str, str] = {}
            self.both_requested = asyncio.Event()
            self.select = asyncio.Event()

        async def request_permission(
            self, *, tool_call: ToolCallUpdate, **kwargs: Any
        ) -> RequestPermissionResponse:
            assert isinstance(tool_call.raw_input, dict)
            path = tool_call.raw_input["path"]
            assert tool_call.field_meta == {"parentToolCallId": f"parent-{path}"}
            self.requests[path] = tool_call.tool_call_id
            if len(self.requests) == 2:
                self.both_requested.set()
            await self.select.wait()
            return RequestPermissionResponse(
                outcome=AllowedOutcome(
                    outcome="selected", option_id="allow_once" if path == "a" else "reject_once"
                )
            )

    connection = PermissionConnection()
    manager = ACPToolProgressManager(connection, "test-session")
    approvals = ACPToolPermissionAdapter(
        connection, "test-session", cwd=tmp_path, tool_handler=manager
    )
    use_id = "provider-call-1"

    async def child(path: str) -> str | None:
        with acp_tool_call_context(parent_tool_call_id=f"parent-{path}"):
            if streamed:
                # This callback is registered on each child's provider stream.
                listener = manager.handle_tool_stream_event
                payload = {"tool_name": "read_file", "tool_use_id": use_id}
                listener("start", payload)
                for _ in range(25):
                    listener("delta", {**payload, "chunk": path})
                await manager.get_tool_call_id_for_tool_use(use_id)
                listener("stop", payload)
            args = {"path": path}
            permission = await approvals.check_permission("read_file", "fs", args, use_id)
            assert permission.allowed is (path == "a")
            if not permission.allowed:
                await manager.on_tool_permission_denied("read_file", "fs", use_id)
                return None
            return await manager.on_tool_start("read_file", "fs", args, use_id)

    children = asyncio.gather(child("a"), child("b"))
    try:
        await asyncio.wait_for(connection.both_requested.wait(), timeout=5)
        # An unrelated top-level task cannot resolve either child's raw ID.
        assert await manager.get_tool_call_id_for_tool_use(use_id) is None
    finally:
        connection.select.set()
        allowed_id, denied_id = await children

    assert allowed_id is not None and allowed_id == connection.requests["a"]
    assert denied_id is None
    assert connection.requests["a"] != connection.requests["b"]

    # Execution completion can run outside the original parent context.
    await manager.on_tool_complete(allowed_id, success=True)
    await manager.finish_turn(manager.pending_stream_updates())
    for path, expected in (("a", "completed"), ("b", "failed")):
        call_id = connection.requests[path]
        updates = [update for update in connection.notifications if update.tool_call_id == call_id]
        starts = [update for update in updates if update.session_update == "tool_call"]
        assert len(starts) == 1
        assert starts[0].field_meta == {"parentToolCallId": f"parent-{path}"}
        terminals = [
            update.status for update in updates if update.status in ("completed", "failed")
        ]
        assert terminals == [expected]
        if streamed:
            preview = next(update for update in updates if "(streaming:" in update.title)
            assert preview.content[0].content.text == path * 25
        with acp_tool_call_context(parent_tool_call_id=f"parent-{path}"):
            assert await manager.get_tool_call_id_for_tool_use(use_id) is None
    assert {update.tool_call_id for update in connection.notifications} == set(
        connection.requests.values()
    )


@pytest.mark.asyncio
async def test_finish_turn_does_not_revisit_a_call_completed_while_sending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BlockedFailureConnection(FakeAgentSideConnection):
        def __init__(self) -> None:
            super().__init__()
            self.sending_failure = asyncio.Event()
            self.release = asyncio.Event()

        async def session_update(
            self, session_id: str = "", update: Any = None, **kwargs: Any
        ) -> None:
            if update.status == "failed":
                self.sending_failure.set()
                await self.release.wait()
            await super().session_update(session_id=session_id, update=update, **kwargs)

    connection = BlockedFailureConnection()
    manager = ACPToolProgressManager(connection, "test-session")
    log_error = Mock()
    monkeypatch.setattr("fast_agent.acp.tool_progress.logger.error", log_error)

    with acp_tool_call_context(parent_tool_call_id="first-child"):
        orphan = await manager.ensure_tool_call_exists("call-1", "read_file", "fs")
    with acp_tool_call_context(parent_tool_call_id="second-child"):
        completed = await manager.ensure_tool_call_exists("call-2", "read_file", "fs")

    drain = asyncio.create_task(manager.finish_turn(manager.pending_stream_updates()))
    try:
        await asyncio.wait_for(connection.sending_failure.wait(), timeout=5)
        await manager.on_tool_complete(completed, success=True)
    finally:
        connection.release.set()
        await drain

    assert [
        (update.tool_call_id, update.status)
        for update in connection.notifications
        if update.status in ("completed", "failed")
    ] == [(completed, "completed"), (orphan, "failed")]
    # The old loop still tried to update the tracker after it had forgotten the second call.
    log_error.assert_not_called()
    for parent, use_id in (("first-child", "call-1"), ("second-child", "call-2")):
        with acp_tool_call_context(parent_tool_call_id=parent):
            assert await manager.get_tool_call_id_for_tool_use(use_id) is None
