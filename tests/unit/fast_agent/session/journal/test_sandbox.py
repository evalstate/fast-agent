"""Branch-local PTC objects and checked installation on an idle, synthetic agent."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest
from mcp_types import TextContent

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import ProgrammaticToolCallingSettings, Settings
from fast_agent.context import Context
from fast_agent.mcp.common import McpDestination
from fast_agent.ptc import PTC_TOOL_NAME
from fast_agent.ptc.catalog import PtcBindings, ToolRoute
from fast_agent.ptc.store import SandboxStore
from fast_agent.session.journal.records import Ref, Root, Value
from fast_agent.session.journal.sandbox import SandboxScope, decode_sandbox, encode_sandbox

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

pytestmark = pytest.mark.skipif(os.name != "posix", reason="local PTC helpers")
_TWICE = "@persist\ndef twice(n: int): return n * 2"


@pytest.fixture
def scope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SandboxScope:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    return SandboxScope(tmp_path, tmp_path / "directory", "coder", "i:a", "b")


class _Objects:
    def __init__(self) -> None:
        self.objects: dict[Ref, bytes] = {}

    def put(self, data: bytes) -> Ref:
        ref = Ref.of(data)
        self.objects[ref] = data
        return ref

    def read(self, ref: Ref) -> bytes:
        return self.objects[ref]


@asynccontextmanager
async def _agent(*, enabled: bool = True, helpers: bool = True) -> AsyncGenerator[McpAgent]:
    pytest.importorskip("pydantic_monty")
    ptc = ProgrammaticToolCallingSettings(
        enabled=enabled, function_persistence="session" if enabled and helpers else "off"
    )
    agent = McpAgent(
        AgentConfig("coder", servers=[], shell=False, skills=[]),
        context=Context(config=Settings(session_history=False, ptc=ptc)),
    )
    try:
        await agent._list_cached_tools()
        yield agent
    finally:
        await agent.shutdown()


async def _run(agent: McpAgent, code: str) -> str:
    result = await agent.call_tool(PTC_TOOL_NAME, {"code": code})
    block = result.content[0]
    assert isinstance(block, TextContent)
    assert not result.is_error, block.text
    return block.text


@pytest.mark.asyncio
async def test_tagged_data_binding_intent_and_eviction_order(scope: SandboxScope) -> None:
    objects = _Objects()
    store = SandboxStore()
    write = store.functions()["store"]
    value = {(1, b"\x00"): {"$set": [{2, 4}, frozenset({"a", "b"}), float("-inf")]}}
    await write("tagged", value)
    await write("error", RuntimeError("settled"))
    store.retain_output("oldest")
    store.retain_output("manual")
    await write("truncated_output_2", "keep")
    store.retain_output("newer")

    route = ToolRoute("mcp", "s__t", McpDestination("s", "t"))
    intent = PtcBindings({"t": route}, {"s__t": route}, ("retired",))
    root = encode_sandbox(store, intent, scope, objects.put)
    image = decode_sandbox(root, scope, objects.read, output_index=7)
    restored = image.store
    assert restored is not None and image.bindings == intent
    assert restored.keys() == store.keys()
    load = restored.functions()["load"]
    assert await load("tagged") == value
    error = await load("error")
    assert type(error) is RuntimeError and str(error) == "settled"
    assert restored.retain_output("next", max_entries=2) == "truncated_output_8"
    assert "truncated_output_1" not in restored.keys()
    assert await load("truncated_output_2") == "keep"
    assert await load("truncated_output_3") == "newer"
    with pytest.raises(ValueError, match="output handle"):
        decode_sandbox(
            root.model_copy(update={"output_index": 1}), scope, objects.read, output_index=7
        )

    invalid = PtcBindings({"not a function": route}, {})
    with pytest.raises(ValueError, match="function name"):
        decode_sandbox(
            encode_sandbox(None, invalid, scope, objects.put), scope, objects.read, output_index=0
        )


@pytest.mark.asyncio
async def test_switch_is_detached_and_never_transfers_exec_provenance(
    scope: SandboxScope, monkeypatch: pytest.MonkeyPatch
) -> None:
    objects = _Objects()
    async with _agent() as agent:
        store = agent.ptc_store
        assert store is not None
        await _run(agent, 'await store("src", "def old(n): return n + 1")')
        await _run(agent, _TWICE)
        assert store.literal_source("src")
        root = encode_sandbox(store, agent.ptc_bindings, scope, objects.put)
        assert root.helper_index and root.registry
        await _run(agent, 'await forget_helper("twice")')
        await _run(agent, '@persist\ndef sibling(): return 99\nawait store("other", 3)')
        assert store.retain_output("displaced") == "truncated_output_1"
        image = decode_sandbox(root, scope, objects.read, output_index=4)
        assert image.store is not None and image.store is not store
        assert image.store.literal_source("src") is None
        assert agent.ptc_bindings.helper_names == ("sibling", "twice")
        assert "other" in store.keys()

        listing = AsyncMock(wraps=agent.aggregator.list_tools_with_prepared_tags)
        monkeypatch.setattr(agent.aggregator, "list_tools_with_prepared_tags", listing)
        await image.install(agent)
        listing.assert_awaited_once_with(refresh=False)
        assert store.keys() == ("src",)
        assert store.literal_source("src") is None
        assert store.helpers.resolve("old").summary.saved_in is None
        assert agent.ptc_bindings.helper_names == ("twice",)
        assert "Result:\n10" in await _run(agent, "twice(5)")
        assert store.retain_output("after") == "truncated_output_5"

        empty = encode_sandbox(None, None, scope, objects.put)
        assert empty == Root()
        await decode_sandbox(empty, scope, objects.read, output_index=0).install(agent)
        assert not store.keys() and store.function_state is None
        assert not store.helpers.summaries() and not agent.ptc_bindings.helper_names
        assert store.retain_output("after empty") == "truncated_output_6"
    async with _agent(enabled=False) as disabled:
        await decode_sandbox(Root(), scope, objects.read, output_index=6).install(disabled)
        assert disabled.ptc_store is None


@pytest.mark.asyncio
async def test_verified_helper_only_fork_and_scope_substitution(scope: SandboxScope) -> None:
    objects = _Objects()
    async with _agent() as agent:
        await _run(agent, _TWICE)
        root = encode_sandbox(agent.ptc_store, agent.ptc_bindings, scope, objects.put)
    assert not root.values and isinstance(root.registry, Ref)
    for foreign in (
        replace(scope, instance="i", revision="a:b"),
        replace(scope, revision="sibling"),
        replace(scope, instance="another"),
        replace(scope, agent="other"),
        replace(scope, directory=scope.directory / "copy"),
        replace(scope, workspace=scope.workspace / "other"),
    ):
        with pytest.raises(ValueError, match="unverified"):
            decode_sandbox(root, foreign, objects.read, output_index=0)
    forged = objects.put(objects.read(root.registry).replace(b"n * 2", b"n * 3"))
    with pytest.raises(ValueError, match="unverified"):
        decode_sandbox(
            root.model_copy(update={"registry": forged}), scope, objects.read, output_index=0
        )

    image = decode_sandbox(root, scope, objects.read, output_index=0)
    fork = replace(scope, directory=scope.directory / "fork", instance="fork")
    independent = _Objects()
    copied = encode_sandbox(image.store, image.bindings, fork, independent.put)
    assert copied.registry != root.registry
    async with _agent() as target:
        runtime = target._ptc.runtime()
        assert runtime is not None
        runtime.set_helper_provider("different")
        with pytest.raises(ValueError, match="provider"):
            image.check_policy(target)
        runtime.set_helper_provider(None)
        await decode_sandbox(copied, fork, independent.read, output_index=0).install(target)
        assert "Result:\n8" in await _run(target, "twice(4)")


@pytest.mark.asyncio
async def test_seal_failure_and_policy_mismatch_are_not_data_only_resume(
    scope: SandboxScope, monkeypatch: pytest.MonkeyPatch
) -> None:
    objects = _Objects()
    async with _agent() as agent:
        await _run(agent, _TWICE + '\nawait store("data", 5)')
        root = encode_sandbox(agent.ptc_store, agent.ptc_bindings, scope, objects.put)
        image = decode_sandbox(root, scope, objects.read, output_index=0)
        bad = scope.workspace / "not-a-directory"
        bad.touch()
        monkeypatch.setenv("XDG_STATE_HOME", str(bad))
        unavailable = encode_sandbox(agent.ptc_store, agent.ptc_bindings, scope, objects.put)
        assert unavailable.values == root.values and unavailable.registry == "unavailable"
        with pytest.raises(ValueError, match="unavailable"):
            decode_sandbox(unavailable, scope, objects.read, output_index=0)
        with pytest.raises(ValueError, match="unverified"):
            decode_sandbox(root, scope, objects.read, output_index=0)
    async with _agent(helpers=False) as target:
        await _run(target, 'await store("untouched", 1)')
        with pytest.raises(ValueError, match="policy"):
            await image.install(target)
        assert target.ptc_store is not None and target.ptc_store.keys() == ("untouched",)
        assert not target.ptc_bindings.helper_names


@pytest.mark.asyncio
async def test_invalid_even_if_authenticated(scope: SandboxScope) -> None:
    objects = _Objects()
    async with _agent() as agent:
        await _run(agent, _TWICE)
        store = agent.ptc_store
        assert store is not None and store.function_state is not None
        state = json.loads(store.function_state)
        state["definitions"][0]["source"] += "\nprint(1)"
        store.update_functions(json.dumps(state, separators=(",", ":")))
        root = encode_sandbox(store, agent.ptc_bindings, scope, objects.put)
        with pytest.raises(ValueError):
            decode_sandbox(root, scope, objects.read, output_index=0)


@pytest.mark.parametrize(
    "data",
    [
        b'{"version":2,"value":1}',
        b'{"version":1,"value":{"$tuple":3}}',
        b'{"version":1,"value":{"$bytes":"!"}}',
        b'{"version":1,"value":{"$other":1}}',
        b'{"version":1,"value":0,"value":1}',
    ],
)
def test_bad_values_fail_during_detached_read(scope: SandboxScope, data: bytes) -> None:
    objects = _Objects()
    root = Root(values=(Value(key="a", data=objects.put(data)),))
    with pytest.raises(ValueError):
        decode_sandbox(root, scope, objects.read, output_index=0)
