from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from mcp_types import TextContent

from fast_agent.config import get_settings, update_global_settings
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.session import SessionManager, reset_session_manager, set_session_manager
from tests.support.command_surface import (
    CommandSurfaceAgent,
    CommandSurfaceProvider,
    dispatch_live_command,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.integration
@pytest.mark.asyncio
async def test_dispatch_session_flow_updates_session_state(tmp_path: Path) -> None:
    old_settings = get_settings()
    home = tmp_path / "env"
    update_global_settings(old_settings.model_copy(update={"home": str(home)}))
    reset_session_manager()

    try:
        manager = SessionManager(home_override=home)
        set_session_manager(manager)
        provider = CommandSurfaceProvider({"main": CommandSurfaceAgent(name="main")})

        create_result = await dispatch_live_command(
            "/session new sprint",
            prompt_provider=provider,
            session_manager=manager,
        )
        pin_result = await dispatch_live_command(
            "/session pin Sprint work",
            prompt_provider=provider,
            session_manager=manager,
        )
        await dispatch_live_command(
            "/session list",
            prompt_provider=provider,
            session_manager=manager,
        )

        assert create_result.handled
        assert pin_result.handled

        current_session = manager.current_session
        assert current_session is not None
        assert current_session.snapshot.metadata.pinned is True
        assert current_session.snapshot.metadata.title == "Sprint work"

        emitted = "\n".join(provider._agent("main").display.messages)
        assert "Created session:" in emitted
        assert current_session.session_id in emitted
        assert "Pinned session:" in emitted
        assert "Sessions:" in emitted
        assert "(pin)" in emitted
    finally:
        update_global_settings(old_settings)
        reset_session_manager()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_dispatch_history_rewind_updates_history_and_prefills_buffer() -> None:
    agent = CommandSurfaceAgent(
        name="main",
        message_history=[
            PromptMessageExtended(
                role="user",
                content=[TextContent(type="text", text="first question")],
            ),
            PromptMessageExtended(
                role="assistant",
                content=[TextContent(type="text", text="first answer")],
            ),
            PromptMessageExtended(
                role="user",
                content=[TextContent(type="text", text="second question")],
            ),
            PromptMessageExtended(
                role="assistant",
                content=[TextContent(type="text", text="second answer")],
            ),
        ],
    )
    provider = CommandSurfaceProvider({"main": agent})

    result = await dispatch_live_command(
        "/history rewind 2",
        prompt_provider=provider,
    )

    assert result.buffer_prefill == "second question"
    assert [message.role for message in agent.message_history] == ["user", "assistant"]
    assert agent.message_history[0].first_text() == "first question"
    assert agent.message_history[1].first_text() == "first answer"
    assert any("History rewound" in message for message in agent.display.messages)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_dispatch_history_save_writes_file_in_no_home(tmp_path: Path) -> None:
    target = tmp_path / "history.json"
    agent = CommandSurfaceAgent(
        name="main",
        message_history=[
            PromptMessageExtended(
                role="user",
                content=[TextContent(type="text", text="save this")],
            ),
            PromptMessageExtended(
                role="assistant",
                content=[TextContent(type="text", text="saved")],
            ),
        ],
    )
    provider = CommandSurfaceProvider({"main": agent}, no_home_mode=True)

    result = await dispatch_live_command(
        f"/history save {target}",
        prompt_provider=provider,
    )

    assert result.handled is True
    assert target.exists()
    assert any(f"History saved to {target}" in message for message in agent.display.messages)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_dispatch_history_load_restores_file_without_session(tmp_path: Path) -> None:
    target = tmp_path / "history.json"
    source = CommandSurfaceAgent(
        name="main",
        message_history=[
            PromptMessageExtended(
                role="user",
                content=[TextContent(type="text", text="reload this")],
            )
        ],
    )
    provider = CommandSurfaceProvider({"main": source}, no_home_mode=True)
    await dispatch_live_command(f"/history save {target}", prompt_provider=provider)

    source.clear()
    await dispatch_live_command(f"/history load {target}", prompt_provider=provider)

    assert [message.first_text() for message in source.message_history] == ["reload this"]
    assert any(f"Loaded 1 message from {target}" in message for message in source.display.messages)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_dispatch_hash_agent_sets_message_handoff() -> None:
    provider = CommandSurfaceProvider(
        {
            "main": CommandSurfaceAgent(name="main"),
            "review": CommandSurfaceAgent(name="review"),
        }
    )

    from unittest.mock import AsyncMock

    send = AsyncMock(return_value="reply")
    result = await dispatch_live_command(
        "##review please assess this change",
        prompt_provider=provider,
        quiet_send_func=send,
    )

    assert result.handled is True
    send.assert_awaited_once_with("please assess this change", "review")
    assert result.buffer_prefill is None


@pytest.mark.integration
@pytest.mark.asyncio
async def test_dispatch_attach_command_prefills_buffer_with_file_tokens(tmp_path: Path) -> None:
    attachment = tmp_path / "scan.pdf"
    attachment.write_bytes(b"%PDF-1.4")

    provider = CommandSurfaceProvider({"main": CommandSurfaceAgent(name="main")})

    result = await dispatch_live_command(
        f"/attach {attachment}",
        prompt_provider=provider,
    )

    assert result.buffer_prefill is not None
    assert result.append_prefill
    assert result.buffer_prefill.startswith("^file:")
    assert str(attachment) in result.buffer_prefill


@pytest.mark.integration
@pytest.mark.asyncio
async def test_dispatch_attach_clear_removes_only_local_tokens() -> None:
    provider = CommandSurfaceProvider({"main": CommandSurfaceAgent(name="main")})

    result = await dispatch_live_command(
        "/attach clear",
        prompt_provider=provider,
    )

    from unittest.mock import Mock

    from fast_agent.ui.live.controller import LiveSessionController
    from fast_agent.ui.live.model import SessionActivityStore
    from fast_agent.ui.live.reducer import ActivityReducer

    store = SessionActivityStore()
    controller = LiveSessionController(store=store, reducer=ActivityReducer(store))
    view = Mock()
    view.get_buffer.return_value = "compare ^file:/tmp/a.png with ^demo:file:///tmp/ref keep this"
    controller.active_view = view
    controller.apply_slash_outcome(result)
    view.set_buffer.assert_called_once_with("compare with ^demo:file:///tmp/ref keep this")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_dispatch_attach_command_rejects_directories(tmp_path: Path) -> None:
    provider = CommandSurfaceProvider({"main": CommandSurfaceAgent(name="main")})

    result = await dispatch_live_command(
        f"/attach {tmp_path}",
        prompt_provider=provider,
    )

    assert result.buffer_prefill is None


@pytest.mark.integration
@pytest.mark.asyncio
async def test_dispatch_mcp_list_reports_attached_and_detached_servers() -> None:
    provider = CommandSurfaceProvider(
        {"main": CommandSurfaceAgent(name="main")},
        attached_mcp_servers=["local"],
        detached_mcp_servers=["docs"],
    )

    result = await dispatch_live_command(
        "/mcp list",
        prompt_provider=provider,
    )

    emitted = "\n".join(provider._agent("main").display.messages)
    assert result.handled is True
    assert "Attached MCP servers: local" in emitted
    assert "Configured but detached: docs" in emitted
