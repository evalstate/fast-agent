"""Tool result images show exactly once in the live TUI, whichever path produced them.

Drives the real agent → (PTC) dispatch → ``LiveDisplay`` path. In the live TUI images are
recorded where a tool finishes: nested PTC calls record their own images, while the outer
``exec_sandbox`` result never records any, so media the sandbox code hands back to the
model (already shown at the nested call) is not shown again.
"""

from __future__ import annotations

import base64
from io import BytesIO
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from mcp_types import CallToolResult, ImageContent, TextContent, Tool
from PIL import Image

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import ProgrammaticToolCallingSettings, Settings
from fast_agent.context import Context
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.mcp.mcp_aggregator import NamespacedTool
from fast_agent.mcp_server_registry import ServerRegistry
from fast_agent.tools import image_gen
from fast_agent.types import RequestParams
from fast_agent.ui.live.display_adapter import LiveDisplay
from fast_agent.ui.live.model import ImageBlockItem, SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer

if TYPE_CHECKING:
    from pathlib import Path

pytest.importorskip("pydantic_monty")


def _png(color: tuple[int, int, int]) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, format="PNG")
    return buf.getvalue()


RED = _png((200, 40, 40))
BLUE = _png((40, 40, 200))


def _image_result(data: bytes) -> CallToolResult:
    return CallToolResult(
        content=[
            ImageContent(
                type="image", data=base64.b64encode(data).decode("ascii"), mime_type="image/png"
            ),
            TextContent(type="text", text="drawn"),
        ]
    )


async def _agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, ptc: bool
) -> tuple[McpAgent, SessionActivityStore]:
    agent = McpAgent(
        AgentConfig("artist", instruction="draw", skills=[], servers=[], cwd=tmp_path),
        context=Context(
            config=Settings(ptc=ProgrammaticToolCallingSettings(enabled=ptc)),
            server_registry=ServerRegistry(),
        ),
    )
    await agent.initialize()
    await agent.attach_llm(ModelFactory.create_factory("passthrough"))
    store = SessionActivityStore()
    agent.display = LiveDisplay(store, ActivityReducer(store))

    # One MCP tool, gallery__draw, returning an image chosen by its "color" argument.
    tool = NamespacedTool(
        tool=Tool(
            name="draw",
            input_schema={"type": "object", "properties": {"color": {"type": "string"}}},
        ),
        server_name="gallery",
        namespaced_tool_name="gallery__draw",
    )
    aggregator = agent._aggregator
    aggregator._namespaced_tool_map = {tool.namespaced_tool_name: tool}
    aggregator._server_to_tool_map = {"gallery": [tool]}

    async def call_tool(_name: str, arguments: dict[str, Any] | None = None, *_a, **_kw):
        return _image_result(BLUE if (arguments or {}).get("color") == "blue" else RED)

    monkeypatch.setattr(aggregator, "call_tool", call_tool)
    return agent, store


def _shown(store: SessionActivityStore) -> list[bytes]:
    return [item.data for item in store.all_items() if isinstance(item, ImageBlockItem)]


async def _sandbox(agent: McpAgent, code: str) -> None:
    payload = {"code": code}
    import json

    await agent.generate(
        f"***CALL_TOOL exec_sandbox {json.dumps(payload)}", RequestParams(max_iterations=2)
    )


@pytest.mark.asyncio
async def test_direct_mcp_tool_image_shows_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, store = await _agent(tmp_path, monkeypatch, ptc=False)
    try:
        await agent.generate(
            '***CALL_TOOL gallery__draw {"color": "red"}', RequestParams(max_iterations=2)
        )
        assert _shown(store) == [RED]
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_mcp_tool_called_from_the_sandbox_shows_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, store = await _agent(tmp_path, monkeypatch, ptc=True)
    try:
        await _sandbox(agent, 'r = await gallery__draw(color="red")\nprint("ok")')
        assert _shown(store) == [RED]
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_media_returned_to_the_model_is_not_shown_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, store = await _agent(tmp_path, monkeypatch, ptc=True)
    try:
        display = agent.display
        assert isinstance(display, LiveDisplay)
        outer_results: list[CallToolResult] = []
        show_tool_result = display.show_tool_result

        def spy(result: CallToolResult, *args: Any, **kwargs: Any) -> None:
            if kwargs.get("tool_name") == "exec_sandbox":
                outer_results.append(result)
            show_tool_result(result, *args, **kwargs)

        monkeypatch.setattr(display, "show_tool_result", spy)
        # The handle in the program value attaches the image to the exec_sandbox result.
        await _sandbox(agent, 'r = await gallery__draw(color="red")\nr')
        [outer] = outer_results
        assert any(isinstance(block, ImageContent) for block in outer.content)
        assert _shown(store) == [RED]
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_each_distinct_image_from_one_sandbox_run_shows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent, store = await _agent(tmp_path, monkeypatch, ptc=True)
    try:
        await _sandbox(
            agent,
            'a = await gallery__draw(color="red")\nb = await gallery__draw(color="blue")\n'
            'c = await gallery__draw(color="red")\n[a, b, c]',
        )
        # Repeats of identical bytes within a turn are collapsed by the reducer.
        assert _shown(store) == [RED, BLUE]
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_builtin_image_tool_called_from_the_sandbox_shows_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    transport = httpx.MockTransport(
        lambda _r: httpx.Response(
            200, json={"data": [{"b64_json": base64.b64encode(BLUE).decode("ascii")}]}
        )
    )
    real_client = httpx.AsyncClient

    def mock_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    monkeypatch.setattr(image_gen.httpx, "AsyncClient", mock_client)
    monkeypatch.setattr(image_gen, "_resolve_backend_endpoint", lambda *_a: ("https://x", {}))
    agent, store = await _agent(tmp_path, monkeypatch, ptc=True)
    try:
        agent.set_image_gen("openai.gpt-image-2.6-flare")
        await _sandbox(agent, 'r = await generate_image(prompt="blue")\nr')
        assert _shown(store) == [BLUE]
        [item] = [i for i in store.all_items() if isinstance(i, ImageBlockItem)]
        assert item.uri is not None and item.uri.startswith("file://")
    finally:
        await agent.shutdown()
