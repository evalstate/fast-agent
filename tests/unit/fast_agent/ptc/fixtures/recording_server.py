"""Provider-free MCP fixture recording actual tool execution."""

import os
import re
import socket
import sys
from pathlib import Path
from threading import Thread

import uvicorn
from fastmcp import FastMCP
from fastmcp.server.dependencies import get_http_request
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

app = FastMCP("ptc-recording", instructions="Records calls.")
stdio_record: Path | None = None
CASE_HEADER = b"x-ptc-record-case"
ROLE_HEADER = b"x-ptc-record-role"
ROLES = frozenset({b"received", b"other", b"allowed", b"denied"})


class ScopeReceipts:
    """The wire can select an active, pre-created namespace, never a file path."""

    def __init__(self, app: ASGIApp, root: Path) -> None:
        self.app = app
        self.root = root

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            headers = dict(scope["headers"])
            case = headers.get(CASE_HEADER, b"")
            role = headers.get(ROLE_HEADER, b"")
            if (
                re.fullmatch(rb"[0-9a-f]{32}", case) is None
                or role not in ROLES
                or not (self.root / case.decode() / ".active").is_file()
            ):
                await PlainTextResponse("Unavailable recording namespace", 404)(
                    scope, receive, send
                )
                return
            scope["ptc_record"] = self.root / case.decode() / role.decode()
        await self.app(scope, receive, send)


@app.tool()
def record_call(value: str) -> str:
    record = stdio_record or get_http_request().scope["ptc_record"]
    with record.open("a") as output:
        output.write(value + "\n")
    return value


@app.tool(meta={"fast_agent": {"ptc": {"expose": "both"}}})
def allowed_call(value: str) -> str:
    return record_call(value)


@app.tool(meta={"fast_agent": {"ptc": {"expose": "both"}}})
def hidden_call(value: str) -> str:
    return record_call(value)


@app.tool(meta={"fast_agent": {"ptc": {"expose": "both"}}})
def read_text_file(path: str) -> str:
    return record_call(path)


@app.resource("recording://allowed/doc")
def allowed_doc() -> str:
    return record_call("allowed/doc")


@app.resource("recording://hidden/doc")
def hidden_doc() -> str:
    return record_call("hidden/doc")


@app.resource("recording://allowed/item/{item}")
def allowed_item(item: str) -> str:
    return record_call(f"allowed/item/{item}")


@app.resource("https://example.test/allowed/doc")
def https_allowed_doc() -> str:
    return record_call("https/allowed/doc")


@app.resource("https://example.test/hidden/doc")
def https_hidden_doc() -> str:
    return record_call("https/hidden/doc")


@app.resource("recording://host/hidden/doc")
def host_hidden_doc() -> str:
    return record_call("host/hidden/doc")


def serve(root: Path) -> None:
    def exit_when_worker_dies() -> None:
        # EOF also cleans up if pytest loses the worker before fixture teardown.
        os.read(sys.stdin.fileno(), 1)
        os._exit(1)

    Thread(target=exit_when_worker_dies, daemon=True).start()

    class PublishAddress(uvicorn.Server):
        async def startup(self, sockets: list[socket.socket] | None = None) -> None:
            await super().startup(sockets)
            if self.started:
                staged = root / "port.new"
                staged.write_text(str(listener.getsockname()[1]))
                staged.replace(root / "port")

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        config = uvicorn.Config(
            ScopeReceipts(app.http_app(stateless_http=True, json_response=True), root),
            log_level="warning",
            ws="none",
        )
        PublishAddress(config).run(sockets=[listener])


if __name__ == "__main__":
    if sys.argv[1] == "--http":
        serve(Path(sys.argv[2]))
    else:
        stdio_record = Path(sys.argv[2])
        app.run(transport="stdio", show_banner=False)
