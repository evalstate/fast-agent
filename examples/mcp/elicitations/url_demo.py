"""Handle modern URL elicitation with an explicit per-agent consent handler."""

import asyncio
from typing import TYPE_CHECKING, cast

from mcp.client.session import ClientRequestContext
from mcp_types import ElicitRequestParams, ElicitRequestURLParams, ElicitResult
from rich.console import Console
from rich.panel import Panel

from fast_agent import FastAgent
from fast_agent.human_input.elicitation_state import elicitation_state
from fast_agent.mcp.helpers.content_helpers import get_text
from fast_agent.ui import show_simple_elicitation_form

if TYPE_CHECKING:
    from fast_agent.agents.mcp_agent import McpAgent

SERVER_NAME = "url_server"
fast = FastAgent("Modern URL Elicitation Demo", quiet=True)
console = Console()


async def url_consent_handler(
    context: ClientRequestContext,
    params: ElicitRequestParams,
) -> ElicitResult:
    """Display a URL and wait for an explicit protocol action."""
    del context
    if not isinstance(params, ElicitRequestURLParams):
        return ElicitResult(action="cancel")

    action, _ = await show_simple_elicitation_form(
        schema={"mode": "url", "url": str(params.url)},
        message=params.message,
        agent_name="url_demo",
        server_name=SERVER_NAME,
    )
    if action == "disable":
        elicitation_state.disable_server(SERVER_NAME)
    if action == "accept" or action == "decline":
        return ElicitResult(action=action)
    return ElicitResult(action="cancel")


@fast.agent(
    "url_demo",
    servers=[SERVER_NAME],
    elicitation_handler=url_consent_handler,
)
async def main() -> None:
    async with fast.run() as agent:
        url_agent = cast("McpAgent", agent.url_demo)
        result = await url_agent.call_tool(
            "request_console_access",
            {"sandbox_id": "sim-t4-small-001"},
        )
        result_text = get_text(result.content[0])
        console.print(Panel(result_text or "No result returned", title="Tool result", expand=False))


if __name__ == "__main__":
    asyncio.run(main())
