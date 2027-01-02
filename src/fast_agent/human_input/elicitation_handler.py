"""Route typed forms to their owning Live session or the standalone terminal."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Awaitable, Callable, Generator, Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from weakref import WeakKeyDictionary

from fast_agent.human_input.elicitation_state import elicitation_state
from fast_agent.human_input.types import HumanInputRequest, HumanInputResponse
from fast_agent.integrations.herdr_lifecycle import herdr_blocked
from fast_agent.tools.elicitation import (
    get_elicitation_input_callback,
    set_elicitation_input_callback,
)
from fast_agent.ui.progress_display import progress_display

if TYPE_CHECKING:
    from fast_agent.ui.live.model import ElicitationResponsePayload, ElicitationSheetRequest

type LiveElicitationPromptFn = Callable[
    [ElicitationSheetRequest], Awaitable[ElicitationResponsePayload]
]


@dataclass(slots=True)
class _LivePrompt:
    """Copied contexts share a mutable registration, invalidated when Live exits."""

    prompt: LiveElicitationPromptFn | None
    loop: asyncio.AbstractEventLoop
    thread_id: int


_live_elicitation_prompt_var: ContextVar[_LivePrompt | None] = ContextVar(
    "fast_agent_live_elicitation_prompt",
    default=None,
)
_live_elicitation_prompts_by_owner: dict[int, list[_LivePrompt]] = {}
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
) -> _LivePrompt | None:
    if owner is not None:
        stack = _live_elicitation_prompts_by_owner.get(id(owner))
        if stack:
            return stack[-1]
    cell = _live_elicitation_prompt_var.get()
    return cell if cell is not None and cell.prompt is not None else None


def has_live_elicitation_prompt(owner: object | None = None) -> bool:
    """Return True if a live elicitation prompt handler is currently registered."""
    return _resolve_live_elicitation_prompt(owner) is not None


@contextmanager
def use_live_elicitation_prompt(
    prompt_fn: LiveElicitationPromptFn,
    *,
    owners: Iterable[object] = (),
) -> Generator[None]:
    """Route MCP, tool and Python forms to the owning Live session."""
    cell = _LivePrompt(prompt_fn, asyncio.get_running_loop(), threading.get_ident())
    token = _live_elicitation_prompt_var.set(cell)
    # Keep owner references alive for the duration of the context so object ids cannot be reused.
    owner_refs = _dedupe_owners(owners)
    owner_ids = tuple(id(owner) for owner in owner_refs)
    for owner_id in owner_ids:
        _live_elicitation_prompts_by_owner.setdefault(owner_id, []).append(cell)
    try:
        yield
    finally:
        cell.prompt = None
        for owner_id in owner_ids:
            stack = _live_elicitation_prompts_by_owner.get(owner_id)
            if stack:
                for idx in range(len(stack) - 1, -1, -1):
                    if stack[idx] is cell:
                        stack.pop(idx)
                        break
                if not stack:
                    _live_elicitation_prompts_by_owner.pop(owner_id, None)
        _live_elicitation_prompt_var.reset(token)


def on_live_prompt_thread() -> bool:
    """A synchronous form must never block the thread servicing its input."""
    live = _resolve_live_elicitation_prompt()
    return live is not None and live.thread_id == threading.get_ident()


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
    meta = request.metadata or {}
    schema = meta.get("requested_schema")
    if meta.get("mode") == "url":
        url = meta.get("url") or (schema.get("url") if isinstance(schema, dict) else None)
        return {"mode": "url", "url": str(url or request.description or "")}
    return schema if isinstance(schema, dict) else None


def format_elicitation_result(payload: ElicitationResponsePayload, *, has_schema: bool) -> str:
    """Convert the typed answer to the human-input wire format at its boundary."""
    if payload.action == "accept":
        data = payload.data or {}
        return json.dumps(data) if has_schema else str(data.get("response", ""))
    if payload.action == "decline":
        return "__DECLINED__"
    if payload.action == "disable_server":
        return "__DISABLE_SERVER__"
    return "__CANCELLED__"


async def _prompt_for_elicitation(
    request: ElicitationSheetRequest,
    live: _LivePrompt | None,
    *,
    apply_server_disable: bool,
) -> ElicitationResponsePayload | None:
    from fast_agent.ui.elicitation_form import run_standalone_elicitation
    from fast_agent.ui.live.model import ElicitationResponsePayload

    # Parallel calls and Python forms must not compete for input. Check disable
    # after waiting so a Cancel All choice also cancels the next queued form.
    lock = _prompt_locks.setdefault(asyncio.get_running_loop(), asyncio.Lock())
    async with lock:
        if elicitation_state.is_disabled(request.server_name):
            return None
        elicitation_state.start_elicitation(request.server_name)
        try:
            with herdr_blocked(kind="question"):
                if live is not None:
                    if live.prompt is None:
                        return ElicitationResponsePayload(action="cancel")
                    try:
                        answer = await live.prompt(request)
                    except asyncio.CancelledError:
                        # A closed host can cancel its reply future. Preserve
                        # cancellation of the requesting task itself.
                        task = asyncio.current_task()
                        if task is not None and task.cancelling():
                            raise
                        return ElicitationResponsePayload(action="cancel")
                else:
                    with progress_display.paused():
                        answer = await run_standalone_elicitation(request)
                # The next prompt may run before a worker receives this reply.
                # Custom form handlers decide for themselves whether to disable.
                if apply_server_disable and answer.action == "disable_server":
                    elicitation_state.disable_server(request.server_name)
                return answer
        except (EOFError, KeyboardInterrupt):
            return ElicitationResponsePayload(action="cancel")
        finally:
            elicitation_state.end_elicitation(request.server_name)


async def request_elicitation(
    request: ElicitationSheetRequest,
    *,
    owner: object | None = None,
    apply_server_disable: bool = False,
) -> ElicitationResponsePayload | None:
    """Keep all input on the host loop, even for forms run from a worker thread."""
    live = _resolve_live_elicitation_prompt(owner)
    prompt = _prompt_for_elicitation(request, live, apply_server_disable=apply_server_disable)
    if live is not None and live.loop is not asyncio.get_running_loop():
        future = asyncio.run_coroutine_threadsafe(prompt, live.loop)
        return await asyncio.wrap_future(future)
    return await prompt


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

    from fast_agent.ui.elicitation_form import build_elicitation_request

    schema = _requested_schema(request)
    sheet_request = build_elicitation_request(
        schema=schema,
        agent_name=_effective_agent_name(request, agent_name),
        server_name=server_name or "Unknown Server",
        message=request.prompt,
        request_id=request.request_id,
    )
    answer = await request_elicitation(sheet_request, owner=owner, apply_server_disable=True)
    if answer is None:
        return HumanInputResponse(
            request_id=request.request_id or "",
            response="__CANCELLED__",
            metadata={"auto_cancelled": True, "reason": "Server elicitation disabled by user"},
        )
    return HumanInputResponse(
        request_id=request.request_id or "",
        response=format_elicitation_result(answer, has_schema=schema is not None),
        metadata={"has_schema": schema is not None},
    )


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


# Standalone forms import this module lazily, possibly after an app registered its backend.
if get_elicitation_input_callback() is None:
    set_elicitation_input_callback(_elicitation_adapter)
