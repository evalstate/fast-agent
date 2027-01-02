"""Navigation publishes previews of typed input, not synthetic history rows."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager, closing
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from mcp_types import TextContent

from fast_agent.config import CompactionSettings
from fast_agent.constants import FAST_AGENT_COMPACTION_CHANNEL, MCP_EVENTS_BLOCK_META
from fast_agent.history.compaction import compact_conversation, persist_compacted_session
from fast_agent.history.turns import tool_loop_message
from fast_agent.hooks import session_history
from fast_agent.mcp.prompt import Prompt
from fast_agent.session.formatting import format_session_entries
from fast_agent.session.hydrator import SessionHydrator
from fast_agent.session.journal import application, maintenance
from fast_agent.session.journal.catalog import Pinned
from fast_agent.session.journal.conversation import preview
from fast_agent.session.journal.managed import Replacement, navigate
from fast_agent.session.session_manager import SessionManager
from tests.support.journal import scripted_agent

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

    from fast_agent.agents.mcp_agent import McpAgent
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
    from fast_agent.session.session_manager import Session

pytest.importorskip("pydantic_monty")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="journal requires POSIX storage"),
]


@asynccontextmanager
async def _session(
    workspace: Path, session_id: str | None = None
) -> AsyncGenerator[tuple[Session, McpAgent, SessionManager]]:
    with closing(
        SessionManager(cwd=workspace, home_override=workspace / ".fast-agent", session_format=9)
    ) as manager:
        async with scripted_agent(None, None, None, None) as (agent, _):
            context = agent.context
            assert context is not None and context.config is not None
            context.session_manager = manager
            context.config.session_history = True
            agent.set_session_history_persistence_enabled(True)
            with patch.object(session_history, "get_current_context", return_value=context):
                session = (
                    manager.create_session()
                    if session_id is None
                    else manager.load_session(session_id)
                )
                assert session is not None
                if session_id is not None:
                    hydrated = await SessionHydrator().hydrate_session(
                        session=session, agents={agent.name: agent}, fallback_agent_name=agent.name
                    )
                    assert not hydrated.warnings
                yield session, agent, manager


async def test_switch_back_to_a_compacted_head_keeps_its_typed_previews(workspace: Path) -> None:
    async with _session(workspace) as (session, agent, manager):
        journal = session.journal
        assert journal is not None
        await agent.generate("FIRST user prompt")
        await agent.generate("SECOND user prompt")
        await compact_conversation(agent, settings=CompactionSettings(keep_turns=1))
        await persist_compacted_session(agent)
        await agent.generate('<hc from="peer">queued wake</hc>')

        def listed() -> str:
            return format_session_entries(
                manager.list_sessions(include_empty=False), None, mode="compact"
            )[0]

        original = Pinned(journal.snapshot, agent.name)
        assert original.prompts() == ["FIRST user prompt", "SECOND user prompt"]
        assert any("[COMPACTED HISTORY]" in m.first_text() for m in original.messages())
        assert any("queued wake" in m.first_text() for m in original.messages())
        assert "FIRST user prompt" in listed()

        await session.navigate(agent, journal.view.rewind(agent.name, original.history.turns()[1]))
        assert session.snapshot.metadata.last_user_prompt == "FIRST user prompt"
        await session.navigate(agent, preview(journal.view, agent.name, "b1").selection)
        assert journal.view.cursor(agent.name).tip == original.cursor.tip
        assert "FIRST user prompt" in listed()
        assert session.snapshot.metadata.last_user_prompt == "SECOND user prompt"
        manifest = journal.snapshot.manifest

    saved = application.read_profile(session.directory)
    assert saved.metadata.first_user_preview == "FIRST user prompt"
    assert saved.metadata.last_user_prompt == "SECOND user prompt"

    # Retention can remove both admissions. Only the remaining real text in
    # the compacted history can label this branch now.
    maintenance.maintain(
        workspace / ".fast-agent",
        session.session_id,
        workspace=workspace,
        expected=manifest,
        keep_turns=0,
    )
    async with _session(workspace, session.session_id) as (reopened, agent, _):
        journal = reopened.journal
        assert journal is not None
        await reopened.navigate(agent, preview(journal.view, agent.name, "b2").selection)
        await reopened.navigate(agent, preview(journal.view, agent.name, "b1").selection)
        assert not Pinned(journal.snapshot, agent.name).prompts()
        assert reopened.snapshot.metadata.first_user_preview == "SECOND user prompt"
        assert reopened.snapshot.metadata.last_user_prompt == "SECOND user prompt"


@pytest.mark.parametrize("fresh", [False, True], ids=["edit", "new-baseline"])
async def test_untracked_history_previews_filter_synthetic_rows(
    workspace: Path, fresh: bool
) -> None:
    summary = Prompt.user("[COMPACTED HISTORY] old summary").model_copy(
        update={"channels": {FAST_AGENT_COMPACTION_CHANNEL: []}}
    )
    event = Prompt.user(
        TextContent(type="text", text="MCP wake", meta={MCP_EVENTS_BLOCK_META: True})
    )
    messages = [
        summary,
        Prompt.user("First untracked prompt"),
        Prompt.assistant("transcript reply"),
        Prompt.user("Last untracked prompt"),
        tool_loop_message(Prompt.user("synthetic steering")),
        Prompt.user("<hc>peer wake</hc>"),
        event,
    ]
    async with _session(workspace) as (session, agent, _):
        journal = session.journal
        assert journal is not None
        await agent.generate("Original typed prompt")
        session.set_title("Explicit title")

        async def replace(history: list[PromptMessageExtended], *, fresh: bool) -> None:
            await navigate(
                session, agent, Replacement(journal.view.cursor(agent.name), history, fresh)
            )

        await replace(messages, fresh=fresh)
        branch = journal.view.cursor(agent.name).branch
        assert session.snapshot.metadata.first_user_preview == "First untracked prompt"
        assert session.snapshot.metadata.last_user_prompt == "Last untracked prompt"
        await agent.generate("Follow-up typed prompt")
        await replace([], fresh=True)
        await session.navigate(agent, preview(journal.view, agent.name, branch).selection)

    saved = application.read_profile(session.directory)
    assert saved.metadata.title == "Explicit title"
    assert saved.metadata.first_user_preview == "First untracked prompt"
    assert saved.metadata.last_user_prompt == "Follow-up typed prompt"
