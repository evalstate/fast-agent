"""Session-scoped Live elicitation routing tests."""

from __future__ import annotations

import asyncio
from typing import Any, cast

import pytest
from mcp_types import ElicitRequestFormParams, ElicitResult

from fast_agent.context import Context
from fast_agent.human_input import elicitation_handler
from fast_agent.human_input.elicitation_handler import (
    elicitation_input_callback,
    use_live_elicitation_prompt,
)
from fast_agent.human_input.types import HumanInputRequest
from fast_agent.mcp.client_callback_runtime import MCPClientCallbackRuntime


@pytest.mark.asyncio
async def test_unrelated_task_outside_live_context_is_not_intercepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live_calls: list[str] = []
    legacy_calls: list[str] = []
    live_active = asyncio.Event()

    async def live_prompt(
        req: HumanInputRequest,
        agent_name: str,
        server_name: str,
        schema: dict[str, Any] | None,
    ) -> str:
        del agent_name, server_name, schema
        live_calls.append(req.request_id or "")
        return "FROM_LIVE"

    async def legacy_prompt(
        *,
        request: HumanInputRequest,
        agent_name: str,
        server_name: str,
    ) -> str:
        del agent_name, server_name
        legacy_calls.append(request.request_id or "")
        return "FROM_LEGACY"

    monkeypatch.setattr(elicitation_handler, "_prompt_for_text", legacy_prompt)

    async def unrelated_session() -> str:
        await live_active.wait()
        resp = await elicitation_input_callback(
            HumanInputRequest(request_id="other-1", prompt="Other session prompt?"),
            agent_name="other_agent",
            server_name="other_server",
        )
        return resp.response

    # Spawn unrelated task BEFORE entering use_live_elicitation_prompt so its
    # ContextVar snapshot is outside the Live session.
    unrelated_task = asyncio.create_task(unrelated_session())
    await asyncio.sleep(0)

    with use_live_elicitation_prompt(live_prompt):
        live_active.set()
        result = await unrelated_task

    assert result == "FROM_LEGACY"
    assert live_calls == []
    assert legacy_calls == ["other-1"]


@pytest.mark.asyncio
async def test_child_task_inside_live_context_routes_to_live() -> None:
    live_calls: list[tuple[str, str, str]] = []

    async def live_prompt(
        req: HumanInputRequest,
        agent_name: str,
        server_name: str,
        schema: dict[str, Any] | None,
    ) -> str:
        del schema
        live_calls.append((req.request_id or "", agent_name, server_name))
        return "LIVE_OK"

    with use_live_elicitation_prompt(live_prompt):
        child = asyncio.create_task(
            elicitation_input_callback(
                HumanInputRequest(request_id="child-1", prompt="Approve?"),
                agent_name="coder",
                server_name="tools",
            )
        )
        resp = await child

    assert resp.response == "LIVE_OK"
    assert live_calls == [("child-1", "coder", "tools")]


@pytest.mark.asyncio
async def test_preconnected_mcp_callback_routes_only_to_owning_live_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pre-connected MCP receive tasks route to Live iff their owner belongs to that Live session."""
    live_calls: list[tuple[str, str]] = []
    legacy_calls: list[tuple[str, str]] = []

    async def live_prompt(
        req: HumanInputRequest,
        agent_name: str,
        server_name: str,
        schema: dict[str, Any] | None,
    ) -> str:
        del req, schema
        live_calls.append((agent_name, server_name))
        return '{"value": "LIVE_ANSWER"}'

    async def legacy_prompt(
        *,
        schema: dict[str, Any],
        request: HumanInputRequest,
        agent_name: str,
        server_name: str,
    ) -> str:
        del schema, request
        legacy_calls.append((agent_name, server_name))
        return '{"value": "LEGACY_ANSWER"}'

    monkeypatch.setattr(elicitation_handler, "_prompt_for_schema", legacy_prompt)

    # Even if two sessions share a Context object, distinct aggregators keep them isolated.
    shared_ctx = Context()
    agg_live = object()
    agg_other = object()

    runtime_live = MCPClientCallbackRuntime(
        server_name="srv_live",
        server_config=None,
        agent_name="agent_live",
        aggregator=cast("Any", agg_live),
        context=shared_ctx,
    )
    runtime_other = MCPClientCallbackRuntime(
        server_name="srv_other",
        server_config=None,
        agent_name="agent_other",
        aggregator=cast("Any", agg_other),
        context=shared_ctx,
    )
    assert runtime_live.elicitation_callback is not None
    assert runtime_other.elicitation_callback is not None

    # Simulate MCP client background receive tasks started BEFORE Live entered.
    trigger_live = asyncio.Event()
    trigger_other = asyncio.Event()
    trigger_after_exit = asyncio.Event()
    params = ElicitRequestFormParams(
        message="Enter value",
        requestedSchema={
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
        },
    )

    async def recv_loop_live() -> tuple[Any, Any]:
        await trigger_live.wait()
        first = await runtime_live.elicitation_callback(cast("Any", None), params)
        await trigger_after_exit.wait()
        second = await runtime_live.elicitation_callback(cast("Any", None), params)
        return first, second

    async def recv_loop_other() -> Any:
        await trigger_other.wait()
        return await runtime_other.elicitation_callback(cast("Any", None), params)

    task_live = asyncio.create_task(recv_loop_live())
    task_other = asyncio.create_task(recv_loop_other())
    await asyncio.sleep(0)

    with use_live_elicitation_prompt(live_prompt, owners=(agg_live, shared_ctx)):
        trigger_live.set()
        trigger_other.set()
        res_other = await task_other

    # Trigger owning server again after Live has exited -> must fall back to legacy.
    trigger_after_exit.set()
    res_live_during, res_live_after = await task_live

    assert isinstance(res_live_during, ElicitResult)
    assert res_live_during.action == "accept"
    assert res_live_during.content == {"value": "LIVE_ANSWER"}

    assert isinstance(res_other, ElicitResult)
    assert res_other.action == "accept"
    assert res_other.content == {"value": "LEGACY_ANSWER"}

    assert isinstance(res_live_after, ElicitResult)
    assert res_live_after.action == "accept"
    assert res_live_after.content == {"value": "LEGACY_ANSWER"}

    assert live_calls == [("agent_live", "srv_live")]
    assert legacy_calls == [("agent_other", "srv_other"), ("agent_live", "srv_live")]


@pytest.mark.asyncio
async def test_callback_runtime_without_explicit_owner_does_not_match_global_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live_calls: list[str] = []
    legacy_calls: list[str] = []

    async def live_prompt(
        req: HumanInputRequest,
        agent_name: str,
        server_name: str,
        schema: dict[str, Any] | None,
    ) -> str:
        del agent_name, server_name, schema
        live_calls.append(req.request_id or "")
        return '{"value": "FROM_LIVE"}'

    async def legacy_prompt(
        *,
        schema: dict[str, Any],
        request: HumanInputRequest,
        agent_name: str,
        server_name: str,
    ) -> str:
        del schema, agent_name, server_name
        legacy_calls.append(request.request_id or "")
        return '{"value": "FROM_LEGACY"}'

    monkeypatch.setattr(elicitation_handler, "_prompt_for_schema", legacy_prompt)

    global_ctx = Context()
    runtime = MCPClientCallbackRuntime(
        server_name="unowned",
        server_config=None,
        agent_name="standalone",
        aggregator=None,
        context=None,
    )
    assert runtime.elicitation_callback is not None

    ready = asyncio.Event()
    params = ElicitRequestFormParams(
        message="Prompt",
        requestedSchema={
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
        },
    )

    async def bg_receive() -> Any:
        await ready.wait()
        return await runtime.elicitation_callback(cast("Any", None), params)

    task = asyncio.create_task(bg_receive())
    await asyncio.sleep(0)

    with use_live_elicitation_prompt(live_prompt, owners=(global_ctx,)):
        ready.set()
        res = await task

    assert isinstance(res, ElicitResult)
    assert res.content == {"value": "FROM_LEGACY"}
    assert live_calls == []
    assert len(legacy_calls) == 1


@pytest.mark.asyncio
async def test_nested_owner_live_prompts_restore_previous_owner_handler() -> None:
    owner = object()
    seen: list[str] = []

    async def outer_prompt(
        req: HumanInputRequest,
        agent_name: str,
        server_name: str,
        schema: dict[str, Any] | None,
    ) -> str:
        del req, agent_name, server_name, schema
        seen.append("outer")
        return "OUTER"

    async def inner_prompt(
        req: HumanInputRequest,
        agent_name: str,
        server_name: str,
        schema: dict[str, Any] | None,
    ) -> str:
        del req, agent_name, server_name, schema
        seen.append("inner")
        return "INNER"

    req = HumanInputRequest(request_id="nest-1", prompt="Proceed?")

    with use_live_elicitation_prompt(outer_prompt, owners=(owner,)):
        with use_live_elicitation_prompt(inner_prompt, owners=(owner,)):
            r1 = await elicitation_input_callback(req, owner=owner)
        r2 = await elicitation_input_callback(req, owner=owner)

    assert r1.response == "INNER"
    assert r2.response == "OUTER"
    assert seen == ["inner", "outer"]
    assert id(owner) not in elicitation_handler._live_elicitation_prompts_by_owner


@pytest.mark.asyncio
async def test_task_spawned_inside_live_falls_back_to_legacy_after_live_exits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Persistent tasks created inside Live (e.g. `/mcp connect`) must stop routing to Live once Live exits."""
    live_calls: list[str] = []
    legacy_calls: list[str] = []
    after_exit = asyncio.Event()

    async def live_prompt(
        req: HumanInputRequest,
        agent_name: str,
        server_name: str,
        schema: dict[str, Any] | None,
    ) -> str:
        del agent_name, server_name, schema
        live_calls.append(req.request_id or "")
        return "FROM_LIVE"

    async def legacy_prompt(
        *,
        request: HumanInputRequest,
        agent_name: str,
        server_name: str,
    ) -> str:
        del agent_name, server_name
        legacy_calls.append(request.request_id or "")
        return "FROM_LEGACY"

    monkeypatch.setattr(elicitation_handler, "_prompt_for_text", legacy_prompt)

    async def persistent_child() -> str:
        await after_exit.wait()
        resp = await elicitation_input_callback(
            HumanInputRequest(request_id="after-exit-1", prompt="Still there?"),
            agent_name="coder",
            server_name="connected_in_live",
        )
        return resp.response

    with use_live_elicitation_prompt(live_prompt):
        child_task = asyncio.create_task(persistent_child())
        await asyncio.sleep(0)

    after_exit.set()
    result = await child_task
    assert result == "FROM_LEGACY"
    assert live_calls == []
    assert legacy_calls == ["after-exit-1"]
