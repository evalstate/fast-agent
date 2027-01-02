"""Regular manager restores a verified generation, not neighboring legacy files."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

from fast_agent.llm.provider_types import Provider
from fast_agent.llm.usage_tracking import (
    CompletionTokenUsage,
    PromptTokenUsage,
    TurnUsage,
    UsageSchema,
)
from fast_agent.mcp.prompt import Prompt
from fast_agent.ptc import PTC_TOOL_NAME
from fast_agent.session import SessionHydrationPolicy, SessionHydrator, SessionManager
from fast_agent.session.journal.application import profile
from fast_agent.session.journal.conversation import Objects, observed, started
from fast_agent.session.journal.messages import encode_messages
from fast_agent.session.journal.records import (
    Batch,
    ChildAttempt,
    ChildObserved,
    Initialized,
    Revised,
    Root,
)
from fast_agent.session.journal.storage import Journal
from fast_agent.session.snapshot import StoredSession
from tests.support.journal import scripted_agent

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="private POSIX journal"),
]


@pytest.fixture
def manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[SessionManager]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("FAST_AGENT_SESSION_FORMAT", "9")
    manager = SessionManager(cwd=tmp_path, home_override=tmp_path / ".fast-agent")
    try:
        yield manager
    finally:
        manager.close()


async def _record_spend(journal: Journal) -> None:
    """Spend not present in either selected transcript, including one delegated call."""
    objects = Objects()

    def charge(name: str, cost: float):
        attempt = TurnUsage(
            provider=Provider.OPENAI,
            usage_schema=UsageSchema.OPENAI_CHAT,
            model="previous-model",
            prompt=PromptTokenUsage(total=100),
            completion=CompletionTokenUsage(total=10),
            cost_usd=cost,
        )
        request = started(journal.view.cursor(name))
        return observed(request, [attempt], objects, admitted=False)[0]

    delegated = charge("lead", 0.07)
    child = ChildAttempt(session_id="a" * 32, attempt="helper-call")
    launch = ChildObserved(
        origin=delegated.origin,
        session_id=child.session_id,
        instance="b" * 32,
        through_seq=2,
        segment="c" * 64,
    )
    receipt = delegated.model_copy(update={"attempt": child.key(launch.instance), "child": child})
    await journal.commit(
        Batch(
            instance=journal.view.instance,
            events=(charge("lead", 0.1), charge("peer", 0.2), launch, receipt),
        ),
        tuple(objects.data.values()),
    )


async def test_resume_multiple_agents_and_filter_attempts(manager: SessionManager) -> None:
    session = manager.create_session_with_id("team")
    assert session.journal is not None
    async with (
        scripted_agent(name="lead", enabled=False) as (lead, _),
        scripted_agent(name="peer", enabled=False) as (peer, _),
    ):
        agents = {"lead": lead, "peer": peer}
        for agent in agents.values():
            agent.load_message_history([Prompt.user(agent.name), Prompt.assistant("ok")])
            await session.save_history(agent, agent_registry=agents)
            agent.load_message_history([Prompt.user("stale")])
        await _record_spend(session.journal)
        await session.close_cleanly()
        reopened = manager.load_session("team")
        assert reopened is not None
        (reopened.directory / "history_lead.json").write_text("not a transcript")

        for _ in range(2):
            restored = await SessionHydrator().hydrate_session(
                session=reopened,
                agents=agents,
                fallback_agent_name="lead",
                policy=SessionHydrationPolicy.for_refresh(),
            )
            assert restored.active_agent == "peer"
            assert set(restored.loaded_agents) == set(agents)
            for agent in agents.values():
                assert [m.first_text() for m in agent.message_history] == [agent.name, "ok"]
            assert lead.usage_accumulator and peer.usage_accumulator
            assert [t.cost_usd for t in lead.usage_accumulator.turns] == [0.1, 0.07]
            assert [t.cost_usd for t in peer.usage_accumulator.turns] == [0.2]
            assert [t.cost_usd for t in lead.subagent_usage_accumulator.turns] == [0.07]
            assert not peer.subagent_usage_accumulator.turns


async def test_only_owned_verified_sandbox_can_activate_helpers(
    manager: SessionManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("pydantic_monty")
    session = manager.create_session()
    async with scripted_agent() as (writer, _):
        result = await writer.call_tool(
            PTC_TOOL_NAME,
            {"code": '@persist\ndef twice(n: int): return n * 2\nawait store("number", 7)'},
        )
        assert not result.is_error
        assert writer.ptc_store is not None
        assert writer.ptc_store.retain_output("old") == "truncated_output_1"
        writer.load_message_history([Prompt.user("saved")])
        await session.save_history(writer)
    await session.close_cleanly()
    stored = manager.read_session(session.session_id)
    assert stored is not None
    async with scripted_agent() as (target, llm):
        agents = {"coder": target}
        target.load_message_history([Prompt.user("untouched")])
        with pytest.raises(ValueError, match="owned session"):
            await SessionHydrator().hydrate_session(
                session=stored, agents=agents, fallback_agent_name="coder"
            )
        reopened = manager.load_session(session.session_id)
        assert reopened is not None
        with monkeypatch.context() as no_key:
            no_key.setenv("XDG_STATE_HOME", str(manager.workspace_dir / "other-state"))
            with pytest.raises(ValueError, match="unverified"):
                await SessionHydrator().hydrate_session(
                    session=reopened, agents=agents, fallback_agent_name="coder"
                )
        assert target.message_history[0].first_text() == "untouched"
        assert not target.ptc_bindings.helper_names
        await SessionHydrator().hydrate_session(
            session=reopened, agents=agents, fallback_agent_name="coder"
        )
        assert llm.calls == 0
        assert target.message_history[0].first_text() == "saved"
        assert target.ptc_bindings.helper_names == ("twice",)
        assert target.ptc_store is not None
        assert target.ptc_store.function_state is not None
        assert await target.ptc_store.functions()["load"]("number") == 7
        assert target.ptc_store.retain_output("new") == "truncated_output_2"


async def test_unowned_journal_without_profile_verifies_all_peers_before_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    objects = Objects()
    root = Root(messages=encode_messages([Prompt.user("saved")], objects.put))
    async with (
        Journal.create(tmp_path) as journal,
        scripted_agent(name="lead", enabled=False) as (lead, _),
        scripted_agent(name="peer", enabled=False) as (peer, _),
    ):
        agents = {"lead": lead, "peer": peer}
        initial = tuple(Initialized(agent=name, revision=name, root=root) for name in agents)
        await journal.commit(
            Batch(instance=journal.view.instance, events=initial), tuple(objects.data.values())
        )
        stored = StoredSession(journal.snapshot.path, profile(journal.snapshot))
        stale = StoredSession(stored.directory, stored.snapshot, instance="other-generation")
        with pytest.raises(ValueError, match="instance changed"):
            await SessionHydrator().hydrate_session(
                session=stale, agents=agents, fallback_agent_name="lead"
            )
        assert all(not agent.message_history for agent in agents.values())
        hydrated = await SessionHydrator().hydrate_session(
            session=stored, agents=agents, fallback_agent_name="lead"
        )
        assert set(hydrated.loaded_agents) == set(agents)
        for agent in agents.values():
            assert agent.message_history[0].first_text() == "saved"
            agent.load_message_history([Prompt.user("untouched")])
        prompt = Revised(
            cursor=journal.view.cursor("peer"),
            revision="interrupted",
            cause="prompt",
            turn="pending",
            root=root,
        )
        await journal.commit(Batch(instance=journal.view.instance, events=(prompt,)))
        repair = f"fast-agent session journal repair {stored.session_id} --agent peer"
        with pytest.raises(ValueError, match=repair):
            await SessionHydrator().hydrate_session(
                session=stored, agents=agents, fallback_agent_name="lead"
            )
        for agent in agents.values():
            assert agent.message_history[0].first_text() == "untouched"
