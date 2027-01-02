"""Mid-response steering for interactive public Responses and Codex WebSockets."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from fast_agent.core.logging.logger import get_logger
from fast_agent.llm.model_database import GPT_63_ASTRA_MODEL, ModelDatabase
from fast_agent.llm.provider.openai.responses_events import is_responses_terminal_event
from fast_agent.llm.provider.openai.responses_websocket import ResponsesWebSocketError
from fast_agent.llm.provider.openai.tool_event_helpers import (
    item_type_is_responses_function_tool_call,
)
from fast_agent.llm.provider_types import Provider

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from fast_agent.core.queued_input import QueuedSteer
    from fast_agent.llm.provider.openai.responses_websocket import WebSocketResponsesStream


def supports_steering(provider: Provider, model: str) -> bool:
    if provider is Provider.CODEX_RESPONSES:
        return model in (GPT_63_ASTRA_MODEL, "gpt-6.2-sol")
    return (
        provider is Provider.RESPONSES
        and model.startswith(("gpt-6.", "gpt-6-"))
        and ModelDatabase.supports_response_websocket_provider(model, provider) is True
    )


def _requires_input(item: Any) -> bool:
    return (
        item_type_is_responses_function_tool_call(item.type) or item.type == "mcp_approval_request"
    )


async def read_steerable(
    stream: WebSocketResponsesStream,
    *,
    reserve: Callable[[], Awaitable[QueuedSteer]],
    read: Callable[[WebSocketResponsesStream], Awaitable[tuple[Any, list[str]]]],
    record: Callable[[Any, list[str], str], None],
) -> tuple[Any, list[str]]:
    """Allow one submission per response, including each automatic continuation.

    Acknowledgement only queues input. If a client tool wins the race, retire
    this socket and let the normal tool loop deliver the text after its results.
    The successor's response.created commits the steer before any new output.
    """
    pending: QueuedSteer | None = None
    sender: asyncio.Task[None] | None = None
    accepted_id: str | None = None
    current_id: str | None = None
    interrupted: tuple[Any, list[str]] | None = None

    def release() -> None:
        nonlocal pending
        if pending is not None:
            pending.restore()
            pending = None

    async def send(response_id: str) -> None:
        nonlocal pending
        pending = await reserve()
        try:
            await stream.steer(response_id, pending.text)
        except Exception as error:
            # The original response can still finish. Make the draft available
            # for normal delivery without logging the text or frame payload.
            release()
            get_logger(__name__).warning(
                f"Could not steer this response ({type(error).__name__}). Input requeued."
            )

    def observe(event: Any) -> None:
        nonlocal sender, accepted_id, pending, current_id, interrupted
        kind = getattr(event, "type", None)
        if kind == "response.created" and sender is None:
            response_id = getattr(event.response, "id", None)
            if not response_id or response_id == current_id:
                return
            if pending and interrupted:
                record(*interrupted, pending.text)
                interrupted = None
                pending.delivered()
                pending = None
            current_id = response_id
            accepted_id = None
            sender = asyncio.create_task(send(response_id))
        elif kind == "response.steer.accepted" and pending:
            if event.steer.previous_response_id == current_id:
                accepted_id = event.steer.id
        elif kind == "response.steer.failed" and pending:
            steer = getattr(event, "steer", None)
            if getattr(steer, "previous_response_id", current_id) != current_id:
                return
            if accepted_id and getattr(steer, "id", accepted_id) != accepted_id:
                return
            if sender is None:
                raise ResponsesWebSocketError("Responses steering failed", stream_started=True)
            accepted_id = None
            release()
        elif (
            sender
            and not pending
            and (
                is_responses_terminal_event(kind)
                or kind in ("response.output_item.added", "response.output_item.done")
                and _requires_input(event.item)
            )
        ):
            # A client tool has won the race, or generation has already finished.
            sender.cancel()

    try:
        while True:
            sender = None
            stream.on_event = observe
            try:
                response, summary = await read(stream)
            except (ResponsesWebSocketError, TimeoutError):
                # Until response.created, a rejected or lost handoff must not
                # replay completed work. Never promote a partial answer.
                if interrupted and interrupted[0].status == "completed":
                    return interrupted
                raise
            finally:
                stream.on_event = None
                if sender is not None:
                    sender.cancel()
                    await asyncio.gather(sender, return_exceptions=True)
            details = getattr(response, "incomplete_details", None)
            if (
                not accepted_id
                or pending is None
                or any(_requires_input(item) for item in response.output)
                or (
                    response.status != "completed" and getattr(details, "reason", None) != "steered"
                )
            ):
                break
            interrupted = response, summary
            stream = stream.continuation()

        return response, summary
    finally:
        release()
