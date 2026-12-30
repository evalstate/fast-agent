"""One-shot CLI execution helpers."""

from __future__ import annotations

import json
import sys
from typing import TYPE_CHECKING, Any

import typer
from pydantic import BaseModel

from fast_agent.ui.display_suppression import suppress_interactive_display
from fast_agent.ui.one_shot import one_shot_display

if TYPE_CHECKING:
    from contextlib import AbstractAsyncContextManager

    from fast_agent.cli.runtime.run_request import AgentRunRequest
    from fast_agent.core.agent_app import AgentApp
    from fast_agent.core.harness import HarnessSession
    from fast_agent.interfaces import AgentProtocol
    from fast_agent.llm.structured_schema import StructuredSchemaSource
    from fast_agent.types import PromptMessageExtended, StructuredToolPolicy
    from fast_agent.ui.live.one_shot import OneShotScrollback
    from fast_agent.ui.one_shot import OneShotPayload


def _allow_one_shot_scrollback(request: AgentRunRequest) -> bool:
    return request.mode == "interactive" and not request.is_repl and not request.quiet


def cli_runtime_quiet(request: AgentRunRequest) -> bool:
    """Keep the legacy console and usage summary out of machine-readable stdout."""
    if request.quiet:
        return True
    if request.is_repl:
        from fast_agent.ui.terminal_streams import supports_interactive_live

        return not supports_interactive_live()
    from fast_agent.ui.terminal_streams import supports_one_shot_scrollback

    return not (_allow_one_shot_scrollback(request) and supports_one_shot_scrollback())


def _one_shot_display(
    agent_app: AgentApp,
    agent_obj: AgentProtocol,
    prompt_payload: OneShotPayload,
    request: AgentRunRequest,
) -> AbstractAsyncContextManager[OneShotScrollback | None]:
    return one_shot_display(
        agent_app,
        agent_obj,
        prompt_payload,
        enabled=_allow_one_shot_scrollback(request),
        fallback=suppress_interactive_display(),
    )


async def structured_call(
    agent_obj: Any,
    prompt: Any,
    schema_source: "StructuredSchemaSource",
    structured_tool_policy: "StructuredToolPolicy | None" = None,
) -> tuple[Any | None, Any]:
    request_params = None
    if structured_tool_policy is not None:
        from fast_agent.types import RequestParams

        request_params = RequestParams(structured_tool_policy=structured_tool_policy)

    if isinstance(schema_source, type) and issubclass(schema_source, BaseModel):
        return await agent_obj.structured(prompt, schema_source, request_params)
    if request_params is None:
        return await agent_obj.structured_schema(prompt, schema_source)
    return await agent_obj.structured_schema(prompt, schema_source, request_params)


async def run_one_shot_payload(
    agent_obj: Any,
    prompt_payload: OneShotPayload,
    request: "AgentRunRequest",
    structured_source: Any,
    *,
    agent_app: AgentApp,
    harness_session: "HarnessSession | None" = None,
) -> "PromptMessageExtended":
    agent_name = getattr(agent_obj, "name", request.target_agent_name)
    if structured_source is None:
        async with _one_shot_display(agent_app, agent_obj, prompt_payload, request) as view:
            response = (
                await harness_session.generate(prompt_payload, agent_name=agent_name)
                if harness_session is not None
                else await agent_obj.generate(prompt_payload)
            )
            text = response.last_text() or ""
            if view is not None:
                view.finish(text)
            else:
                print(text)
        return response

    if harness_session is not None:
        parsed, response = await _structured_harness_call(
            harness_session,
            prompt_payload,
            structured_source,
            agent_name=agent_name,
            structured_tool_policy=request.structured_tool_policy,
        )
    else:
        parsed, response = await structured_call(
            agent_obj,
            prompt_payload,
            structured_source,
            request.structured_tool_policy,
        )
    if parsed is None:
        typer.echo(
            "Error: model response did not produce valid JSON matching the structured output schema.",
            err=True,
        )
        raise typer.Exit(1)
    sys.stdout.write(json.dumps(_structured_output_payload(parsed), ensure_ascii=False))
    return response


async def run_fanout_one_shot_payload(
    agent_app: AgentApp,
    parallel_agent: Any,
    prompt_payload: OneShotPayload,
    request: AgentRunRequest,
) -> None:
    async with _one_shot_display(agent_app, parallel_agent, prompt_payload, request) as view:
        if request.message is not None:
            await parallel_agent.send(prompt_payload)
        else:
            await parallel_agent.generate(prompt_payload)
        # The fan-in response is a synthetic aggregate. Only present the branch replies.
        if view is not None:
            view.show_parallel_results(parallel_agent)
        else:
            for branch in parallel_agent.fan_out_agents:
                history = branch.message_history
                if history and history[-1].role == "assistant":
                    print(f"{branch.name}:\n{history[-1].last_text() or ''}")


async def _structured_harness_call(
    harness_session: "HarnessSession",
    prompt: Any,
    schema_source: "StructuredSchemaSource",
    *,
    agent_name: str | None,
    structured_tool_policy: "StructuredToolPolicy | None" = None,
) -> tuple[Any | None, "PromptMessageExtended"]:
    request_params = None
    if structured_tool_policy is not None:
        from fast_agent.types import RequestParams

        request_params = RequestParams(structured_tool_policy=structured_tool_policy)

    if isinstance(schema_source, type) and issubclass(schema_source, BaseModel):
        return await harness_session.structured(
            prompt,
            schema_source,
            agent_name=agent_name,
            request_params=request_params,
        )
    return await harness_session.structured_schema(
        prompt,
        schema_source,
        agent_name=agent_name,
        request_params=request_params,
    )


def _structured_output_payload(parsed: Any) -> Any:
    if isinstance(parsed, BaseModel):
        return parsed.model_dump(mode="json")
    return parsed


__all__ = [
    "cli_runtime_quiet",
    "run_fanout_one_shot_payload",
    "run_one_shot_payload",
    "structured_call",
]
