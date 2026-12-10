"""Tiny stateful stdio MCP server exposing an MCP Apps counter view.

Demonstrates:
- A model+app triggering tool (`show_counter`) linked to `ui://counter/app.html`
- An app-only callback tool (`increment_counter`, `visibility: ["app"]`)
- In-process state (`count`, `server_pid`, `session_id`, `trigger_calls`,
  `increment_calls`) proving callbacks hit the SAME fast-agent MCP connection
  without rerunning the trigger tool.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from mcp.server.mcpserver import MCPServer

APP_HTML_PATH = Path(__file__).resolve().parent / "web" / "dist" / "app.html"
RESOURCE_URI = "ui://counter/app.html"
MCP_APP_MIME_TYPE = "text/html;profile=mcp-app"


@dataclass
class CounterState:
    server_pid: int
    session_id: str
    label: str = "fast-agent Counter"
    count: int = 0
    trigger_calls: int = 0
    increment_calls: int = 0

    def snapshot(self) -> dict[str, int | str]:
        return {
            "label": self.label,
            "count": self.count,
            "server_pid": self.server_pid,
            "session_id": self.session_id,
            "trigger_calls": self.trigger_calls,
            "increment_calls": self.increment_calls,
        }


state = CounterState(server_pid=os.getpid(), session_id=uuid4().hex[:8])
server = MCPServer("fast-agent-counter-demo")


@server.tool(
    name="show_counter",
    title="Show Counter",
    description="Initialize and display the stateful counter MCP App.",
    meta={
        "ui": {
            "resourceUri": RESOURCE_URI,
            "visibility": ["model", "app"],
        }
    },
    structured_output=True,
)
def show_counter(label: str = "fast-agent Counter", initial_value: int = 1) -> dict[str, int | str]:
    state.label = label
    state.count = initial_value
    state.trigger_calls += 1
    return state.snapshot()


@server.tool(
    name="increment_counter",
    title="Increment Counter",
    description="App-only tool that increments the counter on the active MCP session.",
    meta={
        "ui": {
            "resourceUri": RESOURCE_URI,
            "visibility": ["app"],
        }
    },
    structured_output=True,
)
def increment_counter(step: int = 1) -> dict[str, int | str]:
    state.count += step
    state.increment_calls += 1
    return state.snapshot()


@server.resource(
    RESOURCE_URI,
    name="counter-app",
    title="Stateful Counter MCP App",
    description="Bundled MCP Apps view for the stateful counter.",
    mime_type=MCP_APP_MIME_TYPE,
)
def counter_app_html() -> str:
    if not APP_HTML_PATH.is_file():
        raise FileNotFoundError(
            f"Missing built app bundle at {APP_HTML_PATH}. "
            "Run `cd examples/mcp_apps_browser/web && npm install && npm run build` first."
        )
    return APP_HTML_PATH.read_text(encoding="utf-8")


if __name__ == "__main__":
    server.run(transport="stdio")
