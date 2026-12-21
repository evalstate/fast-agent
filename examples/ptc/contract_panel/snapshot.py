"""Check or refresh the compact references from the local runtime, without inference."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import Settings
from fast_agent.context import Context
from fast_agent.llm.model_factory import ModelFactory

CONTRACTS = Path(__file__).resolve().parent / "contracts"
MODEL = "responses.gpt-6.1-terra?reasoning=medium"


async def demo_query(q: str) -> str:
    """Search example data."""
    return q


async def render(shell: str) -> str:
    with patch(
        "fast_agent.tools.local_shell_executor.shell_runtime_info",
        return_value={"name": shell, "path": None},
    ):
        agent = McpAgent(
            AgentConfig(name="probe", servers=[], shell=True, model=MODEL, subagents=False),
            tools=[demo_query],
            context=Context(
                config=Settings(discovery={"tools_enabled": False}),
                ptc_enabled=True,
                ptc_search_forced=True,
            ),
        )
        try:
            await agent.attach_llm(ModelFactory.create_factory(MODEL))
            tools = (await agent.list_tools()).tools
            return next(t.description for t in tools if t.name == "exec_sandbox" and t.description)
        finally:
            await agent.shutdown()


async def main(write: bool) -> int:
    changed = False
    # Keep local project configuration and tool discovery out of the snapshots.
    with TemporaryDirectory() as folder, chdir(folder):
        for name, shell in (("compact", "bash"), ("pwsh", "pwsh")):
            path = CONTRACTS / f"{name}.txt"
            description = await render(shell)
            if path.read_text(encoding="utf-8") != description:
                changed = True
                if write:
                    path.write_text(description, encoding="utf-8")
                print(f"{path.name}: {'updated' if write else 'differs'}")
            else:
                print(f"{path.name}: unchanged")
    return int(changed and not write)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Update compact and pwsh only")
    raise SystemExit(asyncio.run(main(parser.parse_args().write)))
