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
from fast_agent.human_input.elicitation_state import ElicitationState
from fast_agent.human_input.types import HumanInputRequest
from fast_agent.mcp.client_callback_runtime import MCPClientCallbackRuntime
from fast_agent.ui import elicitation_form
from fast_agent.ui.live.model import ElicitationResponsePayload, ElicitationSheetRequest


@pytest.mark.asyncio
async def test_unrelated_task_outside_live_context_is_not_intercepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live_calls: list[str] = []
    standalone_calls: list[str] = []
    live_active = asyncio.Event()

    async def live_prompt(request: ElicitationSheetRequest) -> ElicitationResponsePayload:
        live_calls.append(request.request_id)
        return ElicitationResponsePayload(action="accept", data={"response": "FROM_LIVE"})

    async def standalone_prompt(request: ElicitationSheetRequest) -> ElicitationResponsePayload:
        standalone_calls.append(request.request_id)
        return ElicitationResponsePayload(action="accept", data={"response": "FROM_STANDALONE"})

    monkeypatch.setattr(elicitation_form, "run_standalone_elicitation", standalone_prompt)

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

    assert result == "FROM_STANDALONE"
    assert live_calls == []
    assert standalone_calls == ["other-1"]


@pytest.mark.asyncio
async def test_child_task_inside_live_context_routes_to_live() -> None:
    live_calls: list[tuple[str, str, str]] = []

    async def live_prompt(request: ElicitationSheetRequest) -> ElicitationResponsePayload:
        live_calls.append((request.request_id, request.agent_name, request.server_name))
        return ElicitationResponsePayload(action="accept", data={"response": "LIVE_OK"})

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
    standalone_calls: list[tuple[str, str]] = []

    async def live_prompt(request: ElicitationSheetRequest) -> ElicitationResponsePayload:
        live_calls.append((request.agent_name, request.server_name))
        return ElicitationResponsePayload(action="accept", data={"value": "LIVE_ANSWER"})

    async def standalone_prompt(request: ElicitationSheetRequest) -> ElicitationResponsePayload:
        standalone_calls.append((request.agent_name, request.server_name))
        return ElicitationResponsePayload(action="accept", data={"value": "STANDALONE_ANSWER"})

    monkeypatch.setattr(elicitation_form, "run_standalone_elicitation", standalone_prompt)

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
    cb_live = runtime_live.elicitation_callback
    cb_other = runtime_other.elicitation_callback
    assert cb_live is not None
    assert cb_other is not None

    # Simulate MCP client background receive tasks started BEFORE Live entered.
    trigger_live = asyncio.Event()
    trigger_other = asyncio.Event()
    trigger_after_exit = asyncio.Event()
    params = ElicitRequestFormParams(
        message="Enter value",
        requested_schema={
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
        },
    )

    async def recv_loop_live() -> tuple[Any, Any]:
        await trigger_live.wait()
        first = await cb_live(cast("Any", None), params)
        await trigger_after_exit.wait()
        second = await cb_live(cast("Any", None), params)
        return first, second

    async def recv_loop_other() -> Any:
        await trigger_other.wait()
        return await cb_other(cast("Any", None), params)

    task_live = asyncio.create_task(recv_loop_live())
    task_other = asyncio.create_task(recv_loop_other())
    await asyncio.sleep(0)

    with use_live_elicitation_prompt(live_prompt, owners=(agg_live, shared_ctx)):
        trigger_live.set()
        trigger_other.set()
        res_other = await task_other

    # Trigger owning server again after Live has exited -> must fall back to standalone.
    trigger_after_exit.set()
    res_live_during, res_live_after = await task_live

    assert isinstance(res_live_during, ElicitResult)
    assert res_live_during.action == "accept"
    assert res_live_during.content == {"value": "LIVE_ANSWER"}

    assert isinstance(res_other, ElicitResult)
    assert res_other.action == "accept"
    assert res_other.content == {"value": "STANDALONE_ANSWER"}

    assert isinstance(res_live_after, ElicitResult)
    assert res_live_after.action == "accept"
    assert res_live_after.content == {"value": "STANDALONE_ANSWER"}

    assert live_calls == [("agent_live", "srv_live")]
    assert standalone_calls == [("agent_other", "srv_other"), ("agent_live", "srv_live")]


@pytest.mark.asyncio
async def test_callback_runtime_without_explicit_owner_does_not_match_global_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live_calls: list[str] = []
    standalone_calls: list[str] = []

    async def live_prompt(request: ElicitationSheetRequest) -> ElicitationResponsePayload:
        live_calls.append(request.request_id)
        return ElicitationResponsePayload(action="accept", data={"value": "FROM_LIVE"})

    async def standalone_prompt(request: ElicitationSheetRequest) -> ElicitationResponsePayload:
        standalone_calls.append(request.request_id)
        return ElicitationResponsePayload(action="accept", data={"value": "FROM_STANDALONE"})

    monkeypatch.setattr(elicitation_form, "run_standalone_elicitation", standalone_prompt)

    global_ctx = Context()
    runtime = MCPClientCallbackRuntime(
        server_name="unowned",
        server_config=None,
        agent_name="standalone",
        aggregator=None,
        context=None,
    )
    cb = runtime.elicitation_callback
    assert cb is not None

    ready = asyncio.Event()
    params = ElicitRequestFormParams(
        message="Prompt",
        requested_schema={
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
        },
    )

    async def bg_receive() -> Any:
        await ready.wait()
        return await cb(cast("Any", None), params)

    task = asyncio.create_task(bg_receive())
    await asyncio.sleep(0)

    with use_live_elicitation_prompt(live_prompt, owners=(global_ctx,)):
        ready.set()
        res = await task

    assert isinstance(res, ElicitResult)
    assert res.content == {"value": "FROM_STANDALONE"}
    assert live_calls == []
    assert len(standalone_calls) == 1


@pytest.mark.asyncio
async def test_nested_owner_live_prompts_restore_previous_owner_handler() -> None:
    owner = object()
    seen: list[str] = []

    async def outer_prompt(request: ElicitationSheetRequest) -> ElicitationResponsePayload:
        seen.append("outer")
        return ElicitationResponsePayload(action="accept", data={"response": "OUTER"})

    async def inner_prompt(request: ElicitationSheetRequest) -> ElicitationResponsePayload:
        seen.append("inner")
        return ElicitationResponsePayload(action="accept", data={"response": "INNER"})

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
async def test_task_spawned_inside_live_falls_back_to_standalone_after_live_exits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Persistent tasks created inside Live (e.g. `/mcp connect`) must stop routing to Live once Live exits."""
    live_calls: list[str] = []
    standalone_calls: list[str] = []
    after_exit = asyncio.Event()

    async def live_prompt(request: ElicitationSheetRequest) -> ElicitationResponsePayload:
        live_calls.append(request.request_id)
        return ElicitationResponsePayload(action="accept", data={"response": "FROM_LIVE"})

    async def standalone_prompt(request: ElicitationSheetRequest) -> ElicitationResponsePayload:
        standalone_calls.append(request.request_id)
        return ElicitationResponsePayload(action="accept", data={"response": "FROM_STANDALONE"})

    monkeypatch.setattr(elicitation_form, "run_standalone_elicitation", standalone_prompt)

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
    assert result == "FROM_STANDALONE"
    assert live_calls == []
    assert standalone_calls == ["after-exit-1"]


@pytest.mark.asyncio
async def test_worker_disable_cancels_queued_prompt_before_callback_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(elicitation_handler, "elicitation_state", ElicitationState())
    owner = object()
    prompted: list[str] = []

    async def disable(request: ElicitationSheetRequest) -> ElicitationResponsePayload:
        prompted.append(request.message)
        return ElicitationResponsePayload(action="disable_server")

    async def worker() -> list[str]:
        results = await asyncio.gather(
            *(
                elicitation_input_callback(
                    HumanInputRequest(prompt=message), server_name="srv", owner=owner
                )
                for message in ("First", "Second")
            )
        )
        return [result.response for result in results]

    with use_live_elicitation_prompt(disable, owners=(owner,)):
        # A custom handler chooses whether to apply a standalone form's disable action.
        form = elicitation_form.ElicitationForm({"properties": {}}, "Custom", "agent", "srv")
        assert await form.run_async() == ("disable", None)
        results = await asyncio.to_thread(lambda: asyncio.run(worker()))
    assert prompted == ["Custom", "First"]
    assert results == ["__DISABLE_SERVER__", "__CANCELLED__"]


@pytest.mark.asyncio
async def test_live_host_dismissal_and_caller_cancellation_are_distinct() -> None:
    waiting = asyncio.Event()

    async def live_prompt(request: ElicitationSheetRequest) -> ElicitationResponsePayload:
        if request.request_id == "dismissed":
            raise asyncio.CancelledError
        if request.request_id == "accepted":
            return ElicitationResponsePayload(
                action="accept", data={"response": "  code\n  answer "}
            )
        waiting.set()
        await asyncio.Event().wait()
        pytest.fail("unreachable")

    async def ask(request_id: str):
        return await elicitation_input_callback(
            HumanInputRequest(request_id=request_id, prompt="Answer?")
        )

    with use_live_elicitation_prompt(live_prompt):
        task = asyncio.create_task(ask("cancel"))
        await waiting.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert (await ask("dismissed")).response == "__CANCELLED__"
        assert (await ask("accepted")).response == "  code\n  answer "
