from pathlib import Path

import pytest

from fast_agent import FastAgent
from fast_agent.session.journal import application
from fast_agent.session.journal.catalog import Pinned

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]


@pytest.fixture
def fast(tmp_path: Path) -> FastAgent:
    config = tmp_path / "fastagent.config.yaml"
    config.write_text("default_model: passthrough\nsession_history: true\n", encoding="utf-8")
    return FastAgent(
        "Workflow journal",
        config_path=str(config),
        workspace=tmp_path,
        home=tmp_path / ".fast-agent",
        parse_cli_args=False,
    )


async def test_chain_persists_child_turns_but_not_the_wrapper(fast: FastAgent):
    @fast.agent(name="first")
    @fast.agent(name="second")
    @fast.chain(name="chain", sequence=["first", "second"])
    async def workflow():
        pass

    async with fast.run() as agent:
        assert await agent.chain.send("delegated turn") == "delegated turn"
        assert agent.chain.message_history == []
        context = agent.first.context
        assert context is not None and context.session_manager is not None
        session = context.session_manager.current_session
        assert session is not None
        directory = session.directory

    snapshot = application.read_snapshot(directory)
    assert set(snapshot.view.agents) == {"first", "second"}
    for child in ("first", "second"):
        saved = Pinned(snapshot, child)
        assert not saved.history.head().in_progress
        assert saved.prompts() == ["delegated turn"]
        assert [(message.role, message.first_text()) for message in saved.messages()] == [
            ("user", "delegated turn"),
            ("assistant", "delegated turn"),
        ]


async def test_planner_persists_direct_schema_inference(fast: FastAgent):
    @fast.agent(name="worker")
    @fast.orchestrator(name="planner", agents=["worker"], use_history=True)
    async def workflow():
        pass

    prompt = '{"answer": 42}'
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "integer"}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    async with fast.run() as agent:
        result, _ = await agent.planner.structured_schema(prompt, schema)
        assert result == {"answer": 42}
        context = agent.planner.context
        assert context is not None and context.session_manager is not None
        session = context.session_manager.current_session
        assert session is not None
        directory = session.directory

    snapshot = application.read_snapshot(directory)
    assert set(snapshot.view.agents) == {"planner"}
    saved = Pinned(snapshot, "planner")
    assert not saved.history.head().in_progress
    assert saved.prompts() == [prompt]
    assert [(message.role, message.first_text()) for message in saved.messages()] == [
        ("user", prompt),
        ("assistant", prompt),
    ]
