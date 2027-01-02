"""Start a simulated t4-small sandbox using request-scoped MCP elicitation."""

import asyncio
from typing import TYPE_CHECKING, cast

from rich.console import Console
from rich.panel import Panel

from fast_agent import FastAgent
from fast_agent.mcp.helpers.content_helpers import get_text

if TYPE_CHECKING:
    from fast_agent.agents.mcp_agent import McpAgent

fast = FastAgent("MCP Elicitation Quickstart", quiet=True)
console = Console()


@fast.agent(
    "sandbox",
    servers=["sandbox_server"],
)
async def main() -> None:
    async with fast.run() as agent:
        console.print(
            "[bold cyan]Local simulation[/bold cyan] · No resources or charges. "
            "Use Tab to move between fields and Ctrl+S to submit."
        )

        sandbox = cast("McpAgent", agent.sandbox)
        result = await sandbox.call_tool("start_t4_small_sandbox", {})
        result_text = get_text(result.content[0])
        console.print(
            Panel(
                result_text or "No result returned",
                title="Simulation result",
                border_style="green",
                expand=False,
            )
        )


if __name__ == "__main__":
    asyncio.run(main())
