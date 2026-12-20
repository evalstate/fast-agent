#!/usr/bin/env python3
"""Local modern Streamable HTTP and scripted model for the terminal documentation demos."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import socket
from pathlib import Path
from typing import TYPE_CHECKING, Any

import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from starlette.requests import Request

PROTOCOL_VERSION = "2026-07-28"
IMAGE_TOOL = "gr1_z_image_turbo_generate"
PROFILE = {"username": "docs-demo", "type": "user", "plan": "free"}
TOOLS = [
    {
        "name": "hf_whoami",
        "title": "Hugging Face profile",
        "description": "Return the example account's public profile. This fixture uses no credentials.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        "outputSchema": {
            "type": "object",
            "properties": {
                "username": {"type": "string", "description": "Public handle"},
                "type": {"type": "string", "enum": ["user", "org"]},
                "plan": {"type": "string", "description": "Account plan"},
            },
            "required": ["username", "type", "plan"],
            "additionalProperties": False,
        },
    },
    {
        "name": IMAGE_TOOL,
        "title": "Z-Image Turbo",
        "description": "Return the Alpine Sunrise example image and report progress.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "resolution": {"type": "string"},
            },
            "required": ["prompt", "resolution"],
        },
    },
]
# Reconstructed from the truecolor half-cells of the earlier Z-Image Turbo cast.
IMAGE = Path(__file__).parent / "docs_fixtures" / "alpine-sunrise.png"


def sse(payload: object) -> str:
    return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"


async def health(_request: Request) -> Response:
    return Response("ready", media_type="text/plain")


async def mcp(request: Request) -> Response:
    payload = await request.json()
    envelope = {"jsonrpc": "2.0", "id": payload.get("id")}
    method = payload["method"]
    params = payload.get("params", {})
    if method == "server/discover":
        result = {
            "supportedVersions": [PROTOCOL_VERSION],
            "serverInfo": {"name": "Hugging Face MCP · Docs fixture", "version": "1.0.0"},
            "capabilities": {"tools": {}},
        }
    elif method == "tools/list":
        result = {"tools": TOOLS, "cacheScope": "private", "ttlMs": 30000}
    elif method == "tools/call" and params["name"] == "hf_whoami":
        result = {
            "content": [{"type": "text", "text": json.dumps(PROFILE)}],
            "structuredContent": PROFILE,
        }
    elif method == "tools/call" and params["name"] == IMAGE_TOOL:
        return StreamingResponse(
            image_stream(envelope, params.get("_meta", {}).get("progressToken")),
            media_type="text/event-stream",
        )
    else:
        return JSONResponse(
            {**envelope, "error": {"code": -32601, "message": f"Unknown method: {method}"}}
        )
    return JSONResponse({**envelope, "result": {"resultType": "complete", **result}})


async def image_stream(envelope: dict[str, object], token: object) -> AsyncIterator[str]:
    for step, message in enumerate(
        ("Preparing canvas", "Rendering the ridgeline", "Finishing reflections"), 1
    ):
        await asyncio.sleep(0.85)
        if token is not None:
            yield sse(
                {
                    "jsonrpc": "2.0",
                    "method": "notifications/progress",
                    "params": {
                        "progressToken": token,
                        "progress": step,
                        "total": 3,
                        "message": message,
                    },
                }
            )
    await asyncio.sleep(0.65)
    yield sse(
        {
            **envelope,
            "result": {
                "resultType": "complete",
                "content": [
                    {"type": "text", "text": "Alpine Sunrise · Z-Image Turbo sample"},
                    {
                        "type": "image",
                        "mimeType": "image/png",
                        "data": base64.b64encode(IMAGE.read_bytes()).decode(),
                    },
                ],
            },
        }
    )


def navigation_reply(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
    """Seed prompt history or walk through two real sandbox calls on the local fixture."""
    replies = {
        "Suggest a title for a trail guide.": "North Ridge on Foot",
        "List three things to pack.": "Water, a map and a windbreaker.",
        "Write a one-line introduction.": "Follow the creek to a lookout above the pines.",
    }
    last = messages[-1]
    if last["role"] == "user":
        for prompt, reply in replies.items():
            if prompt in str(last["content"]):
                return [{"content": reply}], "stop"
        code = 'print(await search_tools(query="whoami", limit=1))'
        call_id = "search"
    elif last["tool_call_id"] == "search":
        assert "async def hf__hf_whoami(" in str(last["content"])
        code = "profile = await hf__hf_whoami()\nprint(profile)"
        call_id = "profile"
    else:
        assert PROFILE["username"] in str(last["content"])
        return [
            {"content": "You’re signed in as **docs-demo** on Hugging Face (Free plan)."}
        ], "stop"

    call = {
        "index": 0,
        "id": call_id,
        "type": "function",
        "function": {"name": "exec_sandbox", "arguments": json.dumps({"code": code})},
    }
    return [{"tool_calls": [call]}], "tool_calls"


async def scripted_model(request: Request) -> Response:
    """Return a tool call or a short follow-up using Chat Completions streaming."""
    payload = await request.json()
    messages = payload["messages"]
    # Chat Completions places tool images in a separate user-role message.
    last = messages[-1]
    if last["role"] == "user" and isinstance(last["content"], list):
        if any(part["type"] == "image_url" for part in last["content"]):
            last = messages[-2]
    deltas: list[dict[str, Any]]
    if payload["model"] == "docs-demo":
        deltas, finish = navigation_reply(messages)
    elif last["role"] == "tool":
        profile_query = last["tool_call_id"] == "call_profile"
        text = (
            "The fixture profile is **docs-demo**."
            if profile_query
            else "**Alpine Sunrise** — warm light over the ridgeline, reflected in a still lake."
        )
        deltas = [
            {"content": word if index == 0 else f" {word}"}
            for index, word in enumerate(text.split())
        ]
        finish = "stop"
    else:
        profile_query = "profile" in str(last["content"]).lower()
        name = "hf_whoami" if profile_query else IMAGE_TOOL
        tool = next(
            t["function"]["name"] for t in payload["tools"] if t["function"]["name"].endswith(name)
        )
        arguments = (
            ["{}"]
            if profile_query
            else [
                '{"prompt":"Alpine lake at sunrise, pine silhouettes, ',
                'snowy mountains and warm reflections",',
                '"resolution":"landscape"}',
            ]
        )
        deltas = [
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_profile" if profile_query else "call_sunrise",
                        "type": "function",
                        "function": {"name": tool, "arguments": ""},
                    }
                ]
            },
            *[
                {"tool_calls": [{"index": 0, "function": {"arguments": argument}}]}
                for argument in arguments
            ],
        ]
        finish = "tool_calls"

    async def chunks() -> AsyncIterator[str]:
        chunk = {
            "id": "chatcmpl-docs-demo",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": payload["model"],
        }
        for delta, reason in [
            ({"role": "assistant"}, None),
            *((d, None) for d in deltas),
            ({}, finish),
        ]:
            yield sse({**chunk, "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]})
            await asyncio.sleep(0.17 if reason is None and finish == "tool_calls" else 0.03)
        yield "data: [DONE]\n\n"

    return StreamingResponse(chunks(), media_type="text/event-stream")


app = Starlette(
    routes=[
        Route("/healthz", health),
        Route("/mcp", mcp, methods=["POST"]),
        Route("/v1/chat/completions", scripted_model, methods=["POST"]),
    ]
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--port-file", type=Path)
    args = parser.parse_args()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", args.port))
        if args.port_file:
            args.port_file.write_text(str(listener.getsockname()[1]), encoding="ascii")
        uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False)).run(
            sockets=[listener]
        )


if __name__ == "__main__":
    main()
