"""Open a stateful MCP App in the browser using fast-agent's MCP connection."""

from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import secrets
import socket
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import uvicorn
from mcp_types import CallToolResult, TextResourceContents
from starlette.applications import Starlette
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from starlette.routing import Route

from fast_agent.config import MCPServerSettings, MCPSettings, Settings
from fast_agent.context import Context
from fast_agent.mcp.app_integrations.mcp_apps import MCP_APPS_MIME_TYPE
from fast_agent.mcp.mcp_aggregator import MCPAggregator
from fast_agent.mcp_server_registry import ServerRegistry

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from starlette.requests import Request

HERE = Path(__file__).resolve().parent
DIST = HERE / "web" / "dist"
SERVER = "counter"
TRIGGER = "show_counter"
CALLBACK = "increment_counter"
TOKEN_HEADER = "x-mcp-app-token"
PLACEHOLDER = "<!-- __BOOTSTRAP_SCRIPT__ -->"


def tool_result(result: CallToolResult) -> dict[str, Any]:
    # The browser SDK expects the standard JSON names, not SDK-specific resultType.
    return result.model_dump(by_alias=True, exclude_none=True, exclude={"result_type"})


@asynccontextmanager
async def demo_app(
    host: str,
    sandbox: str,
    *,
    label: str,
    initial_value: int,
) -> AsyncGenerator[Starlette]:
    if not all((DIST / f"{name}.html").is_file() for name in ("host", "sandbox", "app")):
        raise SystemExit(
            "Build the web assets first: in the web directory, run npm ci and npm run build."
        )
    host_html = (DIST / "host.html").read_text(encoding="utf-8")
    sandbox_html = (DIST / "sandbox.html").read_text(encoding="utf-8")

    settings = Settings(
        mcp=MCPSettings(
            servers={
                SERVER: MCPServerSettings(
                    name=SERVER,
                    transport="stdio",
                    command=sys.executable,
                    args=[str(HERE / "counter_server.py")],
                )
            }
        )
    )
    context = Context(config=settings, server_registry=ServerRegistry(config=settings))
    async with MCPAggregator(
        server_names=[SERVER], connection_persistence=True, context=context, name="mcp-apps-demo"
    ) as mcp:
        config = await mcp.get_app_integration_config(SERVER)
        if not config or not config.enabled:
            raise RuntimeError("The counter server did not expose a valid MCP App.")
        tools = {tool.tool_name: tool for tool in config.tools if tool.is_valid}
        trigger = tools[TRIGGER]
        callback = tools[CALLBACK]
        if callback.linked_resource_uri != trigger.linked_resource_uri or not callback.is_app_only:
            raise RuntimeError("Expected the counter app's app-only increment tool.")
        resource = await mcp.get_resource(str(trigger.linked_resource_uri), server_name=SERVER)
        app_html = next(
            item.text
            for item in resource.contents
            if isinstance(item, TextResourceContents) and item.mime_type == MCP_APPS_MIME_TYPE
        )
        arguments = {"label": label, "initial_value": initial_value}
        initial = await mcp.call_tool(trigger.namespaced_tool_name, arguments)
        if initial.is_error:
            raise RuntimeError(f"Could not invoke the counter tool: {initial.content}")

        token = secrets.token_urlsafe(32)
        bootstrap = {
            "token": token,
            "sandboxUrl": f"{sandbox}/sandbox.html",
            "serverName": SERVER,
            "triggerTool": TRIGGER,
            "allowedCallbackTools": [CALLBACK],
            "toolInput": arguments,
            "toolResult": tool_result(initial),
            "appHtml": app_html,
        }
        # Escaping '<' prevents tool data and App HTML from ending this inert script tag.
        safe_json = json.dumps(bootstrap).replace("<", r"\u003c")
        host_html = host_html.replace(
            PLACEHOLDER,
            f'<script id="mcp-app-bootstrap" type="application/json">{safe_json}</script>',
            1,
        )
        common_headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
        host_header = host.removeprefix("http://")
        sandbox_header = sandbox.removeprefix("http://")
        host_csp = (
            f"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
            f"connect-src 'self'; frame-src {sandbox}; base-uri 'none'; frame-ancestors 'none'"
        )
        sandbox_csp = (
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
            "connect-src 'none'; frame-src 'none'; object-src 'none'; base-uri 'none'; "
            f"form-action 'none'; frame-ancestors {host}"
        )

        async def index(request: Request) -> Response:
            if request.headers.get("host") != host_header:
                return PlainTextResponse("Invalid host", status_code=403)
            return HTMLResponse(
                host_html,
                headers={
                    **common_headers,
                    "Content-Security-Policy": host_csp,
                    "Referrer-Policy": "origin",
                },
            )

        async def proxy(request: Request) -> Response:
            if request.headers.get("host") != sandbox_header:
                return PlainTextResponse("Invalid host", status_code=403)
            return HTMLResponse(
                sandbox_html, headers={**common_headers, "Content-Security-Policy": sandbox_csp}
            )

        async def increment(request: Request) -> Response:
            if (
                request.headers.get("host") != host_header
                or request.headers.get("origin") != host
                or not hmac.compare_digest(
                    request.headers.get(TOKEN_HEADER, "").encode(), token.encode()
                )
            ):
                return PlainTextResponse("Forbidden", status_code=403)
            try:
                call = await request.json()
            except ValueError:
                return PlainTextResponse("Invalid JSON", status_code=400)
            # Do not turn this into a general-purpose MCP proxy.
            if call != {"name": CALLBACK, "arguments": {"step": 1}}:
                return PlainTextResponse("Only the app increment is allowed", status_code=403)
            result = await mcp.call_tool(callback.namespaced_tool_name, {"step": 1})
            return JSONResponse(tool_result(result), headers=common_headers)

        yield Starlette(
            routes=[
                Route("/", index),
                Route("/sandbox.html", proxy),
                Route("/api/tool-call", increment, methods=["POST"]),
            ]
        )


def listener(port: int) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", port))
        sock.listen()
    except OSError:
        sock.close()
        raise
    return sock


async def run(args: argparse.Namespace) -> None:
    with listener(args.host_port) as host_socket, listener(args.sandbox_port) as sandbox_socket:
        host = f"http://127.0.0.1:{host_socket.getsockname()[1]}"
        sandbox = f"http://127.0.0.1:{sandbox_socket.getsockname()[1]}"
        async with demo_app(
            host, sandbox, label=args.label, initial_value=args.initial_value
        ) as app:
            print(f"Open in browser: {host}/", flush=True)
            print(f"Sandbox: {sandbox}/sandbox.html", flush=True)
            server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="off"))
            await server.serve(sockets=[host_socket, sandbox_socket])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host-port", type=int, default=0, help="Loopback host port (0 for auto)")
    parser.add_argument(
        "--sandbox-port", type=int, default=0, help="Loopback sandbox port (0 for auto)"
    )
    parser.add_argument("--label", default="fast-agent Counter")
    parser.add_argument("--initial-value", type=int, default=1)
    try:
        asyncio.run(run(parser.parse_args()))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
