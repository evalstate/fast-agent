"""
Unit tests for ACP tool permission components.

Tests for:
- PermissionStore file persistence
- ACPToolPermissionManager (using test doubles)
"""

import asyncio
from pathlib import Path
from typing import Any

import pytest
from acp.schema import AllowedOutcome, DeniedOutcome, RequestPermissionResponse

from fast_agent.acp.permission_store import (
    PermissionDecision,
    PermissionStore,
)
from fast_agent.acp.tool_permission_adapter import ACPToolPermissionAdapter
from fast_agent.acp.tool_permissions import (
    ACPToolPermissionManager,
)
from fast_agent.acp.tool_progress import ACPToolProgressManager
from fast_agent.acp.tool_titles import build_tool_title

# =============================================================================
# Test Doubles for ACPToolPermissionManager Testing
# =============================================================================


class FakeAgentSideConnection:
    """
    Test double for AgentSideConnection.

    Configure responses via constructor, then use in tests.
    No mocking - this is a real class designed for testing.
    """

    def __init__(
        self,
        permission_responses: dict[str, str] | None = None,
        should_raise: Exception | None = None,
    ):
        """
        Args:
            permission_responses: Map of "server/tool" -> option_id response
                                  e.g., {"server1/tool1": "allow_always"}
            should_raise: If set, request_permission will raise this exception
        """
        self._responses = permission_responses or {}
        self._should_raise = should_raise
        self.permission_requests: list[Any] = []
        self.session_updates: list[dict[str, Any]] = []

    async def request_permission(
        self,
        options: Any = None,
        session_id: str = "",
        tool_call: Any = None,
        **kwargs: Any,
    ) -> RequestPermissionResponse:
        """Fake implementation that returns configured responses (new SDK kwargs style)."""
        # Store the call for assertions
        self.permission_requests.append(
            {
                "options": options,
                "session_id": session_id,
                "tool_call": tool_call,
            }
        )

        if self._should_raise:
            raise self._should_raise

        # Extract tool info from tool_call to determine response
        if tool_call:
            # Title may include args like "server/tool(arg=val)", extract base "server/tool"
            title = tool_call.title
            key = title.split("(")[0] if "(" in title else title
        else:
            key = "unknown"

        option_id = self._responses.get(key, "reject_once")
        if option_id == "cancelled":
            return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))
        return RequestPermissionResponse(
            outcome=AllowedOutcome(outcome="selected", option_id=option_id)
        )

    async def session_update(
        self,
        session_id: str = "",
        update: Any = None,
        **kwargs: Any,
    ) -> None:
        self.session_updates.append(
            {
                "session_id": session_id,
                "update": update,
                "kwargs": kwargs,
            }
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("selected", "allowed"),
    [
        ("allow_once", True),
        ("reject_once", False),
        ("allow_always", False),
        ("reject_always", False),
    ],
)
async def test_ephemeral_approvals_ignore_store_and_reject_unadvertised_options(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, selected: str, allowed: bool
) -> None:
    def fail_store_creation(*args: object, **kwargs: object) -> None:
        pytest.fail("Ephemeral permissions must not open a store")

    monkeypatch.setattr("fast_agent.acp.tool_permissions.PermissionStore", fail_store_creation)
    client = FakeAgentSideConnection(permission_responses={"server/tool": selected})
    manager = ACPToolPermissionManager(client, "session", cwd=tmp_path, persist=False)
    assert manager.permissions_path is None

    for _ in range(2):
        result = await manager.check_permission("tool", "server")
        assert result.allowed is allowed
        assert not result.remember

    assert len(client.permission_requests) == 2
    for request in client.permission_requests:
        assert [option.option_id for option in request["options"]] == ["allow_once", "reject_once"]
    assert not list(tmp_path.iterdir())


@pytest.fixture
def temp_dir(tmp_path: Path) -> Path:
    return tmp_path


def _manager(
    temp_dir: Path, connection: FakeAgentSideConnection | None = None
) -> tuple[ACPToolPermissionManager, FakeAgentSideConnection]:
    connection = connection or FakeAgentSideConnection()
    manager = ACPToolPermissionManager(
        connection=connection,
        session_id="test-session",
        cwd=temp_dir,
    )
    return manager, connection


class TestPermissionStore:
    """Tests for PermissionStore class."""

    @pytest.mark.asyncio
    async def test_returns_none_for_unknown_tools(self, temp_dir: Path) -> None:
        """get() returns None for tools without stored permissions."""
        store = PermissionStore(cwd=temp_dir)
        result = await store.get("unknown_server", "unknown_tool")
        assert result is None

    @pytest.mark.asyncio
    async def test_persists_across_instances(self, temp_dir: Path) -> None:
        """Permissions persist across store instances (file I/O)."""
        # First instance - set permission
        store1 = PermissionStore(cwd=temp_dir)
        await store1.set("server1", "tool1", PermissionDecision.ALLOW_ALWAYS)

        # Second instance - should load from file
        store2 = PermissionStore(cwd=temp_dir)
        result = await store2.get("server1", "tool1")
        assert result == PermissionDecision.ALLOW_ALWAYS

    @pytest.mark.asyncio
    async def test_persists_names_with_delimiters_across_instances(self, temp_dir: Path) -> None:
        """Server and tool names can contain markdown/key delimiters."""
        store1 = PermissionStore(cwd=temp_dir)
        await store1.set("org/server|alpha", "tools/fetch|url", PermissionDecision.ALLOW_ALWAYS)

        store2 = PermissionStore(cwd=temp_dir)

        assert (
            await store2.get("org/server|alpha", "tools/fetch|url")
            == PermissionDecision.ALLOW_ALWAYS
        )
        assert await store2.get("org/server", "alpha/tools/fetch|url") is None

    @pytest.mark.asyncio
    async def test_only_creates_file_when_permission_set(self, temp_dir: Path) -> None:
        """File is only created when first permission is set."""
        store = PermissionStore(cwd=temp_dir)

        # Initially, no file
        assert not store.file_path.exists()

        # Just reading doesn't create file
        await store.get("server1", "tool1")
        assert not store.file_path.exists()

        # Setting permission creates file
        await store.set("server1", "tool1", PermissionDecision.ALLOW_ALWAYS)
        assert store.file_path.exists()

    @pytest.mark.asyncio
    async def test_removes_permission(self, temp_dir: Path) -> None:
        """remove() deletes stored permission."""
        store = PermissionStore(cwd=temp_dir)

        # Set and verify
        await store.set("server1", "tool1", PermissionDecision.ALLOW_ALWAYS)
        assert await store.get("server1", "tool1") == PermissionDecision.ALLOW_ALWAYS
        assert store.file_path.exists()

        # Remove
        removed = await store.remove("server1", "tool1")
        assert removed is True

        # Verify removed
        assert await store.get("server1", "tool1") is None
        assert not store.file_path.exists()

        fresh_store = PermissionStore(cwd=temp_dir)
        assert await fresh_store.get("server1", "tool1") is None

    @pytest.mark.asyncio
    async def test_remove_returns_false_for_missing(self, temp_dir: Path) -> None:
        """remove() returns False for non-existent permissions."""
        store = PermissionStore(cwd=temp_dir)
        removed = await store.remove("server1", "tool1")
        assert removed is False

    @pytest.mark.asyncio
    async def test_clear_removes_all_permissions(self, temp_dir: Path) -> None:
        """clear() removes all stored permissions."""
        store = PermissionStore(cwd=temp_dir)

        # Set multiple permissions
        await store.set("server1", "tool1", PermissionDecision.ALLOW_ALWAYS)
        await store.set("server2", "tool2", PermissionDecision.REJECT_ALWAYS)

        # Clear all
        await store.clear()

        # Verify all removed
        assert await store.get("server1", "tool1") is None
        assert await store.get("server2", "tool2") is None

    @pytest.mark.asyncio
    async def test_file_format_is_human_readable(self, temp_dir: Path) -> None:
        """The permissions file is human-readable markdown."""
        store = PermissionStore(cwd=temp_dir)
        await store.set("my_server", "my_tool", PermissionDecision.ALLOW_ALWAYS)

        # Read the file content
        content = store.file_path.read_text()

        # Check it contains markdown table elements
        assert "| Server | Tool | Permission |" in content
        assert "| my_server | my_tool | allow_always |" in content

    @pytest.mark.asyncio
    async def test_concurrent_access_is_safe(self, temp_dir: Path) -> None:
        """Concurrent access to store is thread-safe."""
        store = PermissionStore(cwd=temp_dir)

        async def set_permission(i: int):
            await store.set(f"server{i}", f"tool{i}", PermissionDecision.ALLOW_ALWAYS)

        # Run many concurrent sets
        await asyncio.gather(*[set_permission(i) for i in range(10)])

        # All should be stored
        for i in range(10):
            assert await store.get(f"server{i}", f"tool{i}") == PermissionDecision.ALLOW_ALWAYS


class TestPermissionStoreEdgeCases:
    """Edge case tests for PermissionStore using real file system."""

    @pytest.mark.parametrize(
        "content",
        [
            "this is not valid markdown table format\nrandom text",
            "",
            "# Permissions\n| Server | Tool | Permission |\n|--------|------|------------|\n",
        ],
        ids=["malformed_markdown", "empty_file", "only_headers"],
    )
    @pytest.mark.asyncio
    async def test_handles_file_without_permissions(self, temp_dir: Path, content: str) -> None:
        """Unusable permission files load as empty without crashing."""
        permissions_file = PermissionStore(cwd=temp_dir).file_path
        permissions_file.parent.mkdir(parents=True, exist_ok=True)
        permissions_file.write_text(content)

        store = PermissionStore(cwd=temp_dir)

        assert await store.get("server1", "tool1") is None

    @pytest.mark.asyncio
    async def test_handles_invalid_permission_values(self, temp_dir: Path) -> None:
        """Should skip invalid permission values in file."""
        permissions_file = PermissionStore(cwd=temp_dir).file_path
        permissions_file.parent.mkdir(parents=True, exist_ok=True)
        permissions_file.write_text(
            """# Permissions
| Server | Tool | Permission |
|--------|------|------------|
| server1 | tool1 | invalid_value |
| server2 | tool2 | allow_always |
"""
        )

        store = PermissionStore(cwd=temp_dir)

        # Invalid value should be skipped
        result1 = await store.get("server1", "tool1")
        assert result1 is None

        # Valid value should be loaded
        result2 = await store.get("server2", "tool2")
        assert result2 == PermissionDecision.ALLOW_ALWAYS

    @pytest.mark.asyncio
    async def test_overwrites_existing_permission(self, temp_dir: Path) -> None:
        """Should overwrite existing permission for same server/tool."""
        store = PermissionStore(cwd=temp_dir)

        await store.set("server1", "tool1", PermissionDecision.ALLOW_ALWAYS)
        await store.set("server1", "tool1", PermissionDecision.REJECT_ALWAYS)

        result = await store.get("server1", "tool1")
        assert result == PermissionDecision.REJECT_ALWAYS

    @pytest.mark.asyncio
    async def test_handles_mixed_valid_invalid_rows(self, temp_dir: Path) -> None:
        """Should handle files with mix of valid and malformed rows."""
        permissions_file = PermissionStore(cwd=temp_dir).file_path
        permissions_file.parent.mkdir(parents=True, exist_ok=True)
        permissions_file.write_text(
            """# Permissions
| Server | Tool | Permission |
|--------|------|------------|
| server1 | tool1 | allow_always |
| malformed row without pipes
| server2 | tool2 | reject_always |
| incomplete |
| server3 | tool3 | allow_always |
"""
        )

        store = PermissionStore(cwd=temp_dir)

        # Valid rows should be loaded
        assert await store.get("server1", "tool1") == PermissionDecision.ALLOW_ALWAYS
        assert await store.get("server2", "tool2") == PermissionDecision.REJECT_ALWAYS
        assert await store.get("server3", "tool3") == PermissionDecision.ALLOW_ALWAYS

    @pytest.mark.asyncio
    async def test_skips_rows_with_blank_server_or_tool_names(self, temp_dir: Path) -> None:
        """Should ignore table rows that cannot identify a server/tool pair."""
        permissions_file = PermissionStore(cwd=temp_dir).file_path
        permissions_file.parent.mkdir(parents=True, exist_ok=True)
        permissions_file.write_text(
            """# Permissions
| Server | Tool | Permission |
|--------|------|------------|
|        | tool1 | allow_always |
| server1 |      | reject_always |
| server2 | tool2 | allow_always |
"""
        )

        store = PermissionStore(cwd=temp_dir)

        assert await store.get("", "tool1") is None
        assert await store.get("server1", "") is None
        assert await store.get("server2", "tool2") == PermissionDecision.ALLOW_ALWAYS


class TestACPToolPermissionAdapter:
    """Tests for MCP permission-handler to ACP permission-manager adaptation."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streamed", [False, True])
    async def test_permission_uses_the_execution_id(self, temp_dir: Path, streamed: bool) -> None:
        connection = FakeAgentSideConnection(permission_responses={"server1/tool1": "allow_once"})
        progress = ACPToolProgressManager(connection, "test-session")
        adapter = ACPToolPermissionAdapter(
            connection=connection,
            session_id="test-session",
            cwd=temp_dir,
            tool_handler=progress,
        )

        provider_id = "provider-call-1"
        if streamed:
            progress.handle_tool_stream_event(
                "start", {"tool_use_id": provider_id, "tool_name": "tool1"}
            )
        result = await adapter.check_permission("tool1", "server1", tool_use_id=provider_id)

        assert result.allowed
        call_id = await progress.on_tool_start("tool1", "server1", tool_use_id=provider_id)
        await progress.on_tool_complete(call_id, success=True)
        assert len(connection.permission_requests) == 1
        assert connection.permission_requests[0]["tool_call"].toolCallId == call_id
        assert call_id != provider_id and call_id != "pending"
        updates = [event["update"] for event in connection.session_updates]
        assert [update.status for update in updates] == ["pending", "in_progress", "completed"]
        assert {update.tool_call_id for update in updates} == {call_id}


class TestACPToolPermissionManager:
    """Tests for ACPToolPermissionManager using test doubles."""

    @pytest.mark.parametrize(
        ("decision", "allowed"),
        [(PermissionDecision.ALLOW_ALWAYS, True), (PermissionDecision.REJECT_ALWAYS, False)],
        ids=["allow_always", "reject_always"],
    )
    @pytest.mark.asyncio
    async def test_uses_stored_decision_without_client_call(
        self, temp_dir: Path, decision: PermissionDecision, allowed: bool
    ) -> None:
        """Stored *_always decisions are honoured without calling the client."""
        store = PermissionStore(cwd=temp_dir)
        await store.set("server1", "tool1", decision)

        connection = FakeAgentSideConnection()
        manager = ACPToolPermissionManager(
            connection=connection,
            session_id="test-session",
            store=store,
        )

        result = await manager.check_permission("tool1", "server1")

        assert result.allowed is allowed
        assert connection.permission_requests == []

    @pytest.mark.asyncio
    async def test_requests_from_client_when_not_stored(self, temp_dir: Path) -> None:
        """Should call client when no stored decision exists."""
        manager, connection = _manager(
            temp_dir, FakeAgentSideConnection(permission_responses={"server1/tool1": "allow_once"})
        )

        arguments = {
            "prompt": "lion",
            "quality": "low",
            "tool_result": "image",
        }
        result = await manager.check_permission("tool1", "server1", arguments)

        assert result.allowed is True
        assert result.remember is False
        assert len(connection.permission_requests) == 1

        # Verify tool_call contains rawInput per ACP spec (now stored as dict)
        request = connection.permission_requests[0]
        assert request["tool_call"] is not None
        assert request["tool_call"].rawInput == arguments
        title = request["tool_call"].title
        assert title == "server1/tool1"
        assert "prompt=lion" not in title
        assert "tool_result=image" not in title

    @pytest.mark.asyncio
    async def test_permission_request_uses_tool_scoped_remembered_labels(
        self,
        temp_dir: Path,
    ) -> None:
        manager, connection = _manager(
            temp_dir, FakeAgentSideConnection(permission_responses={"server1/tool1": "allow_once"})
        )

        await manager.check_permission("tool1", "server1", {"path": "a.txt"})

        options = connection.permission_requests[0]["options"]
        option_names = {option.option_id: option.name for option in options}
        assert option_names["allow_always"] == "Always Allow This Tool"
        assert option_names["reject_always"] == "Never Allow This Tool"

    @pytest.mark.asyncio
    async def test_allow_always_is_tool_scoped_not_argument_scoped(self, temp_dir: Path) -> None:
        manager, connection = _manager(
            temp_dir,
            FakeAgentSideConnection(permission_responses={"server1/tool1": "allow_always"}),
        )

        first = await manager.check_permission("tool1", "server1", {"path": "a.txt"})
        second = await manager.check_permission("tool1", "server1", {"path": "b.txt"})

        assert first.allowed is True
        assert second.allowed is True
        assert len(connection.permission_requests) == 1

    @pytest.mark.asyncio
    async def test_long_arguments_stay_in_raw_input_not_title(self, temp_dir: Path) -> None:
        """Long arguments should stay available without bloating the title."""
        manager, connection = _manager(
            temp_dir, FakeAgentSideConnection(permission_responses={"server1/tool1": "allow_once"})
        )

        long_value = "a" * 120
        arguments = {"payload": long_value}

        result = await manager.check_permission("tool1", "server1", arguments)

        assert result.allowed is True
        request = connection.permission_requests[0]
        title = request["tool_call"].title
        assert title == "server1/tool1"
        assert request["tool_call"].rawInput == arguments

    @pytest.mark.asyncio
    async def test_permission_preview_exposes_targets_not_file_bodies(self, temp_dir: Path) -> None:
        manager, connection = _manager(temp_dir, FakeAgentSideConnection())
        target = str(temp_dir / "étang.txt")
        await manager.check_permission(
            "apply_patch",
            "local_filesystem",
            {"paths": [target, "relative.txt"], "patch": "private-body"},
        )
        call = connection.permission_requests[0]["tool_call"]
        preview = call.content[0].content.text
        assert "étang.txt" in preview and "relative.txt" in preview
        assert "unresolved" in preview
        assert "private-body" not in preview
        assert [loc.path for loc in call.locations] == [target]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "env",
        [{"PRIVATE": "private-value"}, [{"name": "PRIVATE", "value": "private-value"}]],
    )
    async def test_shell_permission_preview_is_literal_and_omits_env_values(
        self, temp_dir: Path, env: object
    ) -> None:
        manager, connection = _manager(temp_dir, FakeAgentSideConnection())
        arguments = {
            "command": "echo ```[link](https://example.org)\n\x1b\u202e",
            "args": ["first arg", "second"],
            "env": env,
        }
        await manager.check_permission("execute", "acp_terminal", arguments)
        call = connection.permission_requests[0]["tool_call"]
        assert call.title == "execute"
        assert call.raw_input == arguments
        preview = call.content[0].content.text
        assert "first arg" in preview and "second" in preview
        assert "PRIVATE" in preview and "private-value" not in preview
        assert "unresolved" in preview
        assert "````" in preview and r"\n\u001b\u202e" in preview

    @pytest.mark.asyncio
    async def test_mcp_permission_does_not_repeat_arbitrary_inputs(self, temp_dir: Path) -> None:
        manager, connection = _manager(temp_dir, FakeAgentSideConnection())
        await manager.check_permission(
            "execute", "remote", {"command": "private", "path": "/private"}
        )
        call = connection.permission_requests[0]["tool_call"]
        assert call.content is None
        assert call.raw_input["command"] == "private"

    @pytest.mark.asyncio
    async def test_builtin_server_omits_server_name_in_title(self, temp_dir: Path) -> None:
        """Built-in ACP tools should omit the server name in titles."""
        manager, connection = _manager(
            temp_dir, FakeAgentSideConnection(permission_responses={"execute": "allow_once"})
        )

        arguments = {"command": "ls"}
        result = await manager.check_permission("execute", "acp_terminal", arguments)

        assert result.allowed is True
        request = connection.permission_requests[0]
        title = request["tool_call"].title
        assert title == "execute"
        assert "acp_terminal" not in title
        assert request["tool_call"].rawInput == arguments

    @pytest.mark.parametrize(
        ("option_id", "allowed", "remember", "stored"),
        [
            ("allow_always", True, True, PermissionDecision.ALLOW_ALWAYS),
            ("reject_always", False, True, PermissionDecision.REJECT_ALWAYS),
            ("allow_once", True, False, None),
            ("reject_once", False, False, None),
        ],
        ids=[
            "persists_allow_always",
            "persists_reject_always",
            "allow_once_does_not_persist",
            "reject_once_does_not_persist",
        ],
    )
    @pytest.mark.asyncio
    async def test_client_decision_persistence(
        self,
        temp_dir: Path,
        option_id: str,
        allowed: bool,
        remember: bool,
        stored: PermissionDecision | None,
    ) -> None:
        """Only *_always client decisions are persisted to the store."""
        manager, _ = _manager(
            temp_dir, FakeAgentSideConnection(permission_responses={"server1/tool1": option_id})
        )

        result = await manager.check_permission("tool1", "server1")

        assert result.allowed is allowed
        assert result.remember is remember
        assert await PermissionStore(cwd=temp_dir).get("server1", "tool1") == stored

    @pytest.mark.asyncio
    async def test_handles_cancelled_response(self, temp_dir: Path) -> None:
        """Should handle cancelled permission requests."""
        manager, connection = _manager(
            temp_dir, FakeAgentSideConnection(permission_responses={"server1/tool1": "cancelled"})
        )

        result = await manager.check_permission("tool1", "server1")

        assert result.allowed is False
        assert result.is_cancelled is True

    @pytest.mark.asyncio
    async def test_fail_safe_denies_on_connection_error(self, temp_dir: Path) -> None:
        """FAIL-SAFE: Should DENY when client communication fails."""
        manager, connection = _manager(
            temp_dir, FakeAgentSideConnection(should_raise=Exception("Connection failed"))
        )

        result = await manager.check_permission("tool1", "server1")

        assert result.allowed is False  # FAIL-SAFE

    @pytest.mark.asyncio
    async def test_session_cache_distinguishes_names_with_slashes(self, temp_dir: Path) -> None:
        """Session cache keys should not collide when names contain slashes."""
        manager, connection = _manager(
            temp_dir,
            FakeAgentSideConnection(permission_responses={"org/server/fetch": "allow_always"}),
        )

        first = await manager.check_permission("fetch", "org/server")
        second = await manager.check_permission("server/fetch", "org")

        assert first.allowed is True
        assert second.allowed is True
        assert len(connection.permission_requests) == 2


def test_build_tool_title_strips_line_breaks() -> None:
    """Tool titles should strip CR/LF characters for display."""
    title = build_tool_title(
        tool_name="do\nthing",
        server_name="server\r",
    )
    assert "\n" not in title
    assert "\r" not in title
