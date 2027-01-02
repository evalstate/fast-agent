"""Native tools for interactive local fast-agent workers via herdr-core."""

from __future__ import annotations

from typing import TYPE_CHECKING, get_type_hints

from pydantic import TypeAdapter

from fast_agent import trace
from fast_agent.core.model_resolution import get_context_cli_model_override, resolve_model_spec
from fast_agent.integrations.herdr_client import (
    HerdrClient,
    HerdrCloseResult,
    HerdrDelegateResult,
    HerdrListResult,
    HerdrReadResult,
    HerdrSendResult,
)
from fast_agent.tools.function_tool_loader import build_default_function_tool

if TYPE_CHECKING:
    from fastmcp.tools import FunctionTool

    from fast_agent.agents.mcp_agent import McpAgent


def build_herdr_tools(agent: McpAgent) -> tuple[FunctionTool, ...]:
    """Bind to this agent, checking its current permissions even for cached tools."""

    def coordinator() -> HerdrClient:
        if agent.herdr_role != "coordinator":
            raise RuntimeError("Herdr coordination is not enabled for this agent.")
        return HerdrClient()

    async def herdr_delegate(
        name: str,
        brief: str,
        cwd: str | None = None,
        model: str | None = None,
        template: str | None = None,
    ) -> HerdrDelegateResult:
        """Delegate to an interactive LLM worker, never a script, watcher or server (use hc run --bg).
        For fast-agent, omit model and template to inherit the model, or specify model.
        Only look up a template with herdr_list(templates=True) for a saved role.
        Adds the reply address and returns after brief submission, not acceptance or completion.
        `started` is a status hint, not an acknowledgment. Do not wait or poll for reports.
        """
        client = coordinator()
        context = agent.context
        settings = context.config if context else None
        if template is not None:
            if model is not None:
                raise ValueError("Choose either model or template, not both.")
            return await client.delegate_template(
                name, brief, template, base=agent._plugin_tool_session_cwd(), cwd=cwd
            )
        if model is None:
            model = resolve_model_spec(
                context, model=agent.config.model, cli_model=get_context_cli_model_override(context)
            ).model
        return await client.spawn(
            name,
            brief,
            base=agent._plugin_tool_session_cwd(),
            cwd=cwd,
            model=model,
            config_path=settings._config_file if settings else None,
            home=settings._fast_agent_home if settings else None,
            no_home=settings._fast_agent_no_home if settings else False,
            session_history=settings.session_history if settings else False,
        )

    async def herdr_send(target: str, message: str) -> HerdrSendResult:
        """Send a message by address or name.

        With this tool, coordinators can message their direct child agents; delegated
        fast-agent workers can message their parent. `sent` means the text was submitted.
        `started`: true if working or the turn advanced, false if neither was observed
        during the check, null if status was unavailable. This does not confirm action
        on the message. Inspect before retrying.
        """
        if agent.herdr_role == "worker":
            settings = agent.context.config if agent.context else None
            if settings is None or not settings._herdr_worker_parent:
                raise RuntimeError("No Herdr worker parent configured.")
            return await HerdrClient().send(target, message, parent=settings._herdr_worker_parent)
        return await coordinator().send(target, message)

    async def herdr_list(templates: bool = False) -> HerdrListResult:
        """List live local children. Set templates=True to include installed agent roles."""
        client = coordinator()
        result = await client.children()
        if templates:
            result["templates"] = await client.templates()
        return result

    async def herdr_read(target: str, lines: int = 0, max_chars: int = 8000) -> HerdrReadResult:
        """Inspect a child's screen plus 0–200 history lines. Return up to 32000 characters."""
        return await coordinator().read(target, lines, max_chars)

    async def herdr_close(target: str) -> HerdrCloseResult:
        """Kill and remove a direct child by address or name after accepting its work."""
        result = await coordinator().close(target)
        trace.canonical("task_stop", task_id=result["address"])
        return result

    return tuple(
        build_default_function_tool(
            fn,
            metadata={
                "fast_agent": {
                    "builtin": "herdr",
                    "inherit_to_clone": False,
                    "ptc": {"returns": TypeAdapter(get_type_hints(fn)["return"]).json_schema()},
                }
            },
        )
        for fn in (herdr_delegate, herdr_send, herdr_list, herdr_read, herdr_close)
    )
