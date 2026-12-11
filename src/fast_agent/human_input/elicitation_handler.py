import asyncio
import json
from collections.abc import Awaitable, Callable, Generator, Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any
from weakref import WeakKeyDictionary

from fast_agent.human_input.elicitation_state import elicitation_state
from fast_agent.human_input.types import (
    HumanInputRequest,
    HumanInputResponse,
)
from fast_agent.integrations.herdr_lifecycle import herdr_blocked
from fast_agent.tools.elicitation import set_elicitation_input_callback
from fast_agent.ui.elicitation_form import (
    show_simple_elicitation_form,
)
from fast_agent.ui.elicitation_style import (
    ELICITATION_STYLE,
)
from fast_agent.ui.progress_display import progress_display
from fast_agent.ui.prompt.turn_input import suspend_turn_input

# Concurrent tool calls (parallel calls, PTC asyncio.gather, multi-request input rounds) can
# elicit at once; the terminal can only show one form, so prompts take turns.
LiveElicitationPromptFn = Callable[
    [HumanInputRequest, str, str, dict[str, Any] | None],
    Awaitable[str],
]
_LivePromptCell = list[LiveElicitationPromptFn | None]
_live_elicitation_prompt_var: ContextVar[_LivePromptCell | None] = ContextVar(
    "fast_agent_live_elicitation_prompt",
    default=None,
)
_live_elicitation_prompts_by_owner: dict[int, list[LiveElicitationPromptFn]] = {}

_prompt_locks: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = WeakKeyDictionary()


def _dedupe_owners(owners: Iterable[object]) -> tuple[object, ...]:
    unique: list[object] = []
    seen: set[int] = set()
    for owner in owners:
        if owner is None:
            continue
        owner_id = id(owner)
        if owner_id not in seen:
            seen.add(owner_id)
            unique.append(owner)
    return tuple(unique)


def _resolve_live_elicitation_prompt(
    owner: object | None = None,
) -> LiveElicitationPromptFn | None:
    if owner is not None:
        stack = _live_elicitation_prompts_by_owner.get(id(owner))
        if stack:
            return stack[-1]
    cell = _live_elicitation_prompt_var.get()
    return cell[0] if cell is not None else None


def has_live_elicitation_prompt(owner: object | None = None) -> bool:
    """Return True if a live elicitation prompt handler is currently registered."""
    return _resolve_live_elicitation_prompt(owner) is not None


@contextmanager
def use_live_elicitation_prompt(
    prompt_fn: LiveElicitationPromptFn,
    *,
    owners: Iterable[object] = (),
) -> Generator[None]:
    """Route MCP and tool elicitation prompts to the owning `--live` session."""
    cell: _LivePromptCell = [prompt_fn]
    token = _live_elicitation_prompt_var.set(cell)
    # Keep owner references alive for the duration of the context so object ids cannot be reused.
    owner_refs = _dedupe_owners(owners)
    owner_ids = tuple(id(owner) for owner in owner_refs)
    for owner_id in owner_ids:
        _live_elicitation_prompts_by_owner.setdefault(owner_id, []).append(prompt_fn)
    try:
        yield
    finally:
        cell[0] = None
        for owner_id in owner_ids:
            stack = _live_elicitation_prompts_by_owner.get(owner_id)
            if stack:
                for idx in range(len(stack) - 1, -1, -1):
                    if stack[idx] is prompt_fn:
                        stack.pop(idx)
                        break
                if not stack:
                    _live_elicitation_prompts_by_owner.pop(owner_id, None)
        _live_elicitation_prompt_var.reset(token)


def _prompt_lock() -> asyncio.Lock:
    return _prompt_locks.setdefault(asyncio.get_running_loop(), asyncio.Lock())


def _effective_agent_name(
    request: HumanInputRequest,
    agent_name: str | None,
) -> str:
    if agent_name:
        return agent_name
    if request.metadata:
        return request.metadata.get("agent_name", "Unknown Agent")
    return "Unknown Agent"


def _requested_schema(request: HumanInputRequest) -> dict[str, Any] | None:
    if not request.metadata:
        return None
    schema = request.metadata.get("requested_schema")
    if isinstance(schema, dict):
        return schema
    if request.metadata.get("mode") == "url":
        return {
            "mode": "url",
            "url": str(request.metadata.get("url") or request.description or ""),
        }
    return None


def _start_elicitation_tracking(server_name: str) -> None:
    elicitation_state.start_elicitation(server_name)
    try:
        from fast_agent.ui import notification_tracker

        notification_tracker.start_elicitation(server_name)
    except Exception:
        # Don't let notification tracking break elicitation
        pass


def _end_elicitation_tracking(server_name: str) -> None:
    elicitation_state.end_elicitation(server_name)
    try:
        from fast_agent.ui import notification_tracker

        notification_tracker.end_elicitation(server_name)
    except Exception:
        # Don't let notification tracking break elicitation
        pass


def _cancelled_response(request_id: str) -> HumanInputResponse:
    return HumanInputResponse(
        request_id=request_id,
        response="__CANCELLED__",
        metadata={"auto_cancelled": True, "reason": "Server elicitation disabled by user"},
    )


async def _prompt_for_schema(
    *,
    schema: dict[str, Any],
    request: HumanInputRequest,
    agent_name: str,
    server_name: str,
) -> str:
    form_action, form_data = await show_simple_elicitation_form(
        schema=schema,
        message=request.prompt,
        agent_name=agent_name,
        server_name=server_name,
    )

    if form_action == "accept" and form_data is not None:
        return json.dumps(form_data)
    if form_action == "decline":
        return "__DECLINED__"
    if form_action == "disable":
        return "__DISABLE_SERVER__"
    return "__CANCELLED__"


async def _prompt_for_text(
    *,
    request: HumanInputRequest,
    agent_name: str,
    server_name: str,
) -> str:
    from prompt_toolkit.shortcuts import input_dialog

    response = await input_dialog(
        title="Input Requested",
        text=f"Agent: {agent_name}\nServer: {server_name}\n\n{request.prompt}",
        style=ELICITATION_STYLE,
    ).run_async()
    return response if response is not None else "__CANCELLED__"


async def _prompt_for_elicitation(
    *,
    request: HumanInputRequest,
    agent_name: str,
    server_name: str,
    schema: dict[str, Any] | None,
    owner: object | None = None,
) -> str:
    live_prompt = _resolve_live_elicitation_prompt(owner)
    if live_prompt is not None:
        try:
            return await live_prompt(request, agent_name, server_name, schema)
        except (KeyboardInterrupt, EOFError, asyncio.CancelledError):
            return "__CANCELLED__"

    with progress_display.paused():
        try:
            if schema:
                return await _prompt_for_schema(
                    schema=schema,
                    request=request,
                    agent_name=agent_name,
                    server_name=server_name,
                )
            return await _prompt_for_text(
                request=request,
                agent_name=agent_name,
                server_name=server_name,
            )
        except (KeyboardInterrupt, EOFError):
            return "__CANCELLED__"


async def elicitation_input_callback(
    request: HumanInputRequest,
    agent_name: str | None = None,
    server_name: str | None = None,
    server_info: dict[str, Any] | None = None,
    *,
    owner: object | None = None,
) -> HumanInputResponse:
    """Request input from a human user for MCP server elicitation requests."""
    del server_info

    effective_agent_name = _effective_agent_name(request, agent_name)
    effective_server_name = server_name or "Unknown Server"

    _start_elicitation_tracking(effective_server_name)

    try:
        request_id = request.request_id or ""
        schema = _requested_schema(request)
        async with _prompt_lock():
            # Checked after waiting, so choosing "disable" in one form cancels queued ones.
            if elicitation_state.is_disabled(effective_server_name):
                return _cancelled_response(request_id)
            with herdr_blocked(kind="question"), suspend_turn_input():
                response = await _prompt_for_elicitation(
                    request=request,
                    agent_name=effective_agent_name,
                    server_name=effective_server_name,
                    schema=schema,
                    owner=owner,
                )
        return HumanInputResponse(
            request_id=request_id,
            response=response.strip(),
            metadata={"has_schema": schema is not None},
        )
    finally:
        _end_elicitation_tracking(effective_server_name)


# Register adapter with fast_agent tools so they can invoke this UI handler without importing types
async def _elicitation_adapter(
    request_payload: dict,
    agent_name: str | None = None,
    server_name: str | None = None,
    server_info: dict[str, Any] | None = None,
) -> str:
    req = HumanInputRequest(**request_payload)
    resp = await elicitation_input_callback(
        request=req, agent_name=agent_name, server_name=server_name, server_info=server_info
    )
    return resp.response if isinstance(resp.response, str) else str(resp.response)


set_elicitation_input_callback(_elicitation_adapter)
