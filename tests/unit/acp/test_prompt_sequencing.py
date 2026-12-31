"""Tests that AgentACPServer serializes overlapping prompts per session.

ACP session/update notifications are only correlated by sessionId, so fast-agent must not
process multiple prompts concurrently for the same session.

This test verifies that a second session/prompt call blocks (queues) behind the first.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from acp.schema import TextContentBlock

from fast_agent.acp.server.agent_acp_server import ACPSessionState, AgentACPServer
from fast_agent.core.agent_app import AgentApp
from fast_agent.core.fastagent import AgentInstance

if TYPE_CHECKING:
    from fast_agent.interfaces import AgentProtocol


@dataclass
class DummyResult:
    text: str
    stop_reason: str = "end_turn"

    def last_text(self) -> str:
        return self.text


class DummyAgent:
    """Minimal agent implementing the subset used by AgentACPServer.prompt()."""

    def __init__(self, started_evt: asyncio.Event, proceed_evt: asyncio.Event, text: str):
        self._started_evt = started_evt
        self._proceed_evt = proceed_evt
        self._text = text
        self.usage_accumulator = None  # Avoid status line branch
        self.config = SimpleNamespace(default=False, model=None)

    async def generate(self, prompt_message: Any, request_params: Any = None) -> DummyResult:
        self._started_evt.set()
        await self._proceed_evt.wait()
        return DummyResult(self._text)


class StatefulAgent:
    """Minimal stateful agent used to verify ACP session isolation."""

    def __init__(self) -> None:
        self.name = "default"
        self.instruction = "Test agent."
        self.turn_count = 0
        self.usage_accumulator = None
        self.config = SimpleNamespace(default=False, model=None)

    async def generate(self, prompt_message: Any, request_params: Any = None) -> DummyResult:
        self.turn_count += 1
        return DummyResult(f"turn {self.turn_count}")


class CapturingConnection:
    def __init__(self) -> None:
        self.notifications: list[dict[str, Any]] = []

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        self.notifications.append(
            {
                "session_id": session_id,
                "update": update,
                "kwargs": kwargs,
            }
        )


@pytest.mark.asyncio
async def test_overlapping_prompts_are_serialized() -> None:
    started1 = asyncio.Event()
    started2 = asyncio.Event()
    proceed1 = asyncio.Event()
    proceed2 = asyncio.Event()

    agent = DummyAgent(started_evt=started1, proceed_evt=proceed1, text="first")

    # Build a minimal AgentInstance.
    # AgentInstance is strongly typed (AgentApp + AgentProtocol), but the ACP server
    # code path under test only uses instance.agents[...].generate(...).
    agents: dict[str, "AgentProtocol"] = {"default": cast("AgentProtocol", agent)}
    instance = AgentInstance(app=AgentApp(agents), agents=agents, registry_version=0)

    async def create_instance() -> AgentInstance:
        return instance

    async def dispose_instance(_instance: AgentInstance) -> None:
        return None

    server = AgentACPServer(
        bootstrap_instance=instance,
        create_instance=create_instance,
        dispose_instance=dispose_instance,
        server_name="test",
        permissions_enabled=False,
    )
    await server.initialize(protocol_version=1)

    session_id = "s-1"
    server.sessions[session_id] = instance
    server._session_state[session_id] = ACPSessionState(session_id=session_id, instance=instance)

    # Prompt 1: start immediately but block inside DummyAgent.generate
    t1 = asyncio.create_task(
        server.prompt(prompt=[TextContentBlock(type="text", text="p1")], session_id=session_id)
    )

    await asyncio.wait_for(started1.wait(), timeout=1.0)

    # Swap in a second agent instance for the second prompt to detect when it actually starts.
    # (We keep it under the same agent name.)
    server.sessions[session_id].agents["default"] = cast(
        "AgentProtocol",
        DummyAgent(started_evt=started2, proceed_evt=proceed2, text="second"),
    )

    # Prompt 2: should queue behind prompt 1 (i.e., should not start yet)
    t2 = asyncio.create_task(
        server.prompt(prompt=[TextContentBlock(type="text", text="p2")], session_id=session_id)
    )

    # Give the event loop a moment; if prompts were concurrent, started2 would be set.
    await asyncio.sleep(0.05)
    assert not started2.is_set(), "Second prompt started while first was still running"

    # Finish prompt 1
    proceed1.set()
    r1 = await asyncio.wait_for(t1, timeout=1.0)
    assert r1.stop_reason in {"end_turn", "end_turn"}  # tolerate mapping

    # Now prompt 2 should start and complete
    await asyncio.wait_for(started2.wait(), timeout=1.0)
    proceed2.set()
    r2 = await asyncio.wait_for(t2, timeout=1.0)
    assert r2.stop_reason in {"end_turn", "end_turn"}


@pytest.mark.asyncio
async def test_cancelled_prompt_does_not_poison_next_acp_turn() -> None:
    started1 = asyncio.Event()
    started2 = asyncio.Event()
    proceed2 = asyncio.Event()

    agent = DummyAgent(started_evt=started1, proceed_evt=asyncio.Event(), text="first")
    agents: dict[str, "AgentProtocol"] = {"default": cast("AgentProtocol", agent)}
    instance = AgentInstance(app=AgentApp(agents), agents=agents, registry_version=0)

    async def create_instance() -> AgentInstance:
        return instance

    async def dispose_instance(_instance: AgentInstance) -> None:
        return None

    server = AgentACPServer(
        bootstrap_instance=instance,
        create_instance=create_instance,
        dispose_instance=dispose_instance,
        server_name="test",
        permissions_enabled=False,
    )
    await server.initialize(protocol_version=1)

    session_id = "s-2"
    server.sessions[session_id] = instance
    server._session_state[session_id] = ACPSessionState(session_id=session_id, instance=instance)

    cancelled_task = asyncio.create_task(
        server.prompt(prompt=[TextContentBlock(type="text", text="p1")], session_id=session_id)
    )

    await asyncio.wait_for(started1.wait(), timeout=1.0)
    await server.cancel(session_id)
    cancelled_response = await asyncio.wait_for(cancelled_task, timeout=1.0)
    assert cancelled_response.stop_reason == "cancelled"

    server.sessions[session_id].agents["default"] = cast(
        "AgentProtocol",
        DummyAgent(started_evt=started2, proceed_evt=proceed2, text="second"),
    )

    next_task = asyncio.create_task(
        server.prompt(prompt=[TextContentBlock(type="text", text="p2")], session_id=session_id)
    )
    await asyncio.wait_for(started2.wait(), timeout=1.0)
    proceed2.set()
    next_response = await asyncio.wait_for(next_task, timeout=1.0)
    assert next_response.stop_reason == "end_turn"


@pytest.mark.asyncio
async def test_prompt_message_id_is_acknowledged_in_response_without_user_echo() -> None:
    started = asyncio.Event()
    proceed = asyncio.Event()
    proceed.set()

    agent = DummyAgent(started_evt=started, proceed_evt=proceed, text="first")
    agents: dict[str, "AgentProtocol"] = {"default": cast("AgentProtocol", agent)}
    instance = AgentInstance(app=AgentApp(agents), agents=agents, registry_version=0)

    async def create_instance() -> AgentInstance:
        return instance

    async def dispose_instance(_instance: AgentInstance) -> None:
        return None

    server = AgentACPServer(
        bootstrap_instance=instance,
        create_instance=create_instance,
        dispose_instance=dispose_instance,
        server_name="test",
        permissions_enabled=False,
    )
    connection = CapturingConnection()
    server.on_connect(cast("Any", connection))
    await server.initialize(protocol_version=1)

    session_id = "s-3"
    message_id = "0f7c7a2c-7db0-4b16-a4df-b8f4a98055a8"
    server.sessions[session_id] = instance
    server._session_state[session_id] = ACPSessionState(session_id=session_id, instance=instance)

    response = await server.prompt(
        prompt=[TextContentBlock(type="text", text="p1")],
        session_id=session_id,
        message_id=message_id,
    )

    assert response.stop_reason == "end_turn"
    assert response.field_meta is not None
    assert response.field_meta["user_message_id"] == message_id
    assert response.model_dump(by_alias=True)["_meta"]["user_message_id"] == message_id

    assert len(connection.notifications) == 1
    agent_update = connection.notifications[0]["update"]
    assert agent_update.session_update == "agent_message_chunk"
    assert agent_update.content.text == "first"


@pytest.mark.asyncio
async def test_connection_scope_isolates_history_per_acp_session() -> None:
    created_agents: list[StatefulAgent] = []

    async def create_instance() -> AgentInstance:
        agent = StatefulAgent()
        created_agents.append(agent)
        agents: dict[str, "AgentProtocol"] = {"default": cast("AgentProtocol", agent)}
        return AgentInstance(app=AgentApp(agents), agents=agents, registry_version=0)

    async def dispose_instance(_instance: AgentInstance) -> None:
        return None

    primary_instance = await create_instance()
    server = AgentACPServer(
        bootstrap_instance=primary_instance,
        create_instance=create_instance,
        dispose_instance=dispose_instance,
        server_name="test",
        permissions_enabled=False,
    )
    connection = CapturingConnection()
    server.on_connect(cast("Any", connection))
    await server.initialize(protocol_version=1)

    session_one = await server.new_session(cwd="/tmp", mcp_servers=[])
    session_one_id = session_one.session_id

    await server.prompt(
        prompt=[TextContentBlock(type="text", text="first")],
        session_id=session_one_id,
    )
    await server.prompt(
        prompt=[TextContentBlock(type="text", text="second")],
        session_id=session_one_id,
    )

    session_two = await server.new_session(cwd="/tmp", mcp_servers=[])
    session_two_id = session_two.session_id
    await server.prompt(
        prompt=[TextContentBlock(type="text", text="fresh")],
        session_id=session_two_id,
    )

    agent_texts = [
        note["update"].content.text
        for note in connection.notifications
        if getattr(note["update"], "session_update", None) == "agent_message_chunk"
    ]
    assert agent_texts == ["turn 1", "turn 2", "turn 1"]
    assert server.sessions[session_one_id] is not server.sessions[session_two_id]
