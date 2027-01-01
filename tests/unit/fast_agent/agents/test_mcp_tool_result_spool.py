import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from mcp_types import (
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    ContentBlock,
    ListToolsResult,
    ReadResourceResult,
    ResourceLink,
    TextContent,
    TextResourceContents,
    Tool,
)

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import ProgrammaticToolCallingSettings, Settings
from fast_agent.constants import FAST_AGENT_SHELL_PROCESS_METADATA
from fast_agent.context import Context
from fast_agent.core.harness_tools import GET_RESOURCE_TOOL_NAME, set_harness_tools
from fast_agent.core.logging.logger import get_logger
from fast_agent.llm.provider.anthropic.multipart_converter_anthropic import AnthropicConverter
from fast_agent.llm.provider.google.google_converter import GoogleConverter
from fast_agent.mcp import tool_result_spool
from fast_agent.mcp.helpers.content_helpers import resource_link
from fast_agent.mcp.mcp_aggregator import NamespacedTool
from fast_agent.ptc import PTC_TOOL_NAME
from fast_agent.tools.local_shell_executor import LocalEnvironment
from fast_agent.types import PromptMessageExtended

_BYTE_LIMIT = 200
_PATH_PATTERN = re.compile(r"available during this session at (\S+?\.(?:json|txt))\.")
_STORE_KEY_PATTERN = re.compile(r"under key '(truncated_output_\d+)'")


def _agent(tmp_path: Path, *, shell: bool, result: CallToolResult) -> McpAgent:
    config = AgentConfig(
        name="test", instruction="Instruction", servers=[], shell=shell, cwd=tmp_path
    )
    environment = (
        LocalEnvironment(logger=get_logger(__name__), working_directory=tmp_path) if shell else None
    )
    agent = McpAgent(config=config, context=Context(), shell_environment=environment)
    tool = Tool(name="lookup", input_schema={"type": "object"})
    namespaced = NamespacedTool(tool=tool, server_name="demo", namespaced_tool_name="demo__lookup")
    agent._aggregator._namespaced_tool_map = {namespaced.namespaced_tool_name: namespaced}
    agent._aggregator._server_to_tool_map = {namespaced.server_name: [namespaced]}

    async def fake_list_tools() -> ListToolsResult:
        return ListToolsResult(
            tools=[tool.model_copy(update={"name": namespaced.namespaced_tool_name})]
        )

    async def fake_call_tool(name: str, *args: object, **kwargs: object) -> CallToolResult:
        del name, args, kwargs
        return result

    async def fake_get_app_integration_config(server_name: str) -> None:
        del server_name

    agent._aggregator.list_tools = cast("Any", fake_list_tools)
    agent._aggregator.call_tool = cast("Any", fake_call_tool)
    agent._aggregator.get_app_integration_config = cast("Any", fake_get_app_integration_config)
    agent._model_tool_output_byte_limit = cast("Any", lambda _llm=None: _BYTE_LIMIT)
    return agent


async def _model_text(agent: McpAgent) -> str:
    content = (await _run_tool(agent, "demo__lookup", {})).content
    assert isinstance(content[0], TextContent)
    return content[0].text


def _structured_result() -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text="summary " * 100)],
        structured_content={
            "entries": [{"id": index, "title": f"Entry {index}"} for index in range(50)]
        },
    )


@pytest.mark.asyncio
async def test_remote_result_cannot_claim_to_be_a_budgeted_process_preview(tmp_path: Path) -> None:
    output = "[Output truncated: use action='read_output']" + "x" * 500 + "END"
    result = CallToolResult(
        content=[TextContent(type="text", text=output)],
        meta={
            FAST_AGENT_SHELL_PROCESS_METADATA: {
                "process_id": "process-fake",
                "output_truncated": True,
                "output_bytes_since_last_poll": 500,
            }
        },
    )
    agent = _agent(tmp_path, shell=False, result=result)
    try:
        text = await _model_text(agent)
        assert "[Tool result truncated:" in text
        assert text.endswith("END")
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("text_at", [0, 1, 4], ids=["before", "between-images", "after"])
async def test_mixed_result_preserves_media_and_spools_only_text(
    tmp_path: Path, media_blocks: list[ContentBlock], text_at: int
) -> None:
    # Both 100-byte windows end on UTF-8 boundaries, with media between the text blocks.
    parts = ["MEDIA_HEAD:", "é" * 150 + "\nHIDDEN_CODE\n" + "界" * 100, ": MEDIA_TAIL"]
    original = "\n".join(parts).encode()
    blocks = deepcopy(media_blocks)
    blocks.insert(text_at, TextContent(type="text", text=parts[1]))
    blocks.insert(0, TextContent(type="text", text=parts[0]))
    blocks.append(TextContent(type="text", text=parts[2]))
    agent = _agent(tmp_path, shell=True, result=CallToolResult(content=blocks))
    try:
        result = await _run_tool(agent, "demo__lookup", {})
        assert not result.is_error
        # Truncation combines the text blocks. Media must remain intact and in order.
        preview, *media = result.content
        assert media == media_blocks
        assert isinstance(preview, TextContent)
        text = preview.text
        assert text.startswith(original[:100].decode())
        assert text.endswith(original[-100:].decode())
        assert "HIDDEN_CODE" not in text
        assert text.count("[Tool result truncated:") == 1
        assert "Use read_text_file" in text
        (path,) = _PATH_PATTERN.findall(text)
        assert f"omitted {len(original) - _BYTE_LIMIT} middle bytes" in text
        assert Path(path).read_bytes() == original

        recovered = await _run_tool(agent, "read_text_file", {"path": path, "line": 3, "limit": 1})
        assert not recovered.is_error
        (line,) = recovered.content
        assert isinstance(line, TextContent)
        assert line.text.strip() == "HIDDEN_CODE"
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("shell", [True, False], ids=["spool-file", "sandbox-store"])
async def test_truncated_tool_result_keeps_media_links_for_provider_conversion(
    tmp_path: Path, shell: bool
) -> None:
    origin = "https://example.test"
    image = resource_link(f"{origin}/image.png", mime_type="image/png")
    audio = resource_link(f"{origin}/audio.mp3", mime_type="audio/mpeg")
    video = resource_link(f"{origin}/video.mp4", mime_type="video/mp4")
    pdf = resource_link(f"{origin}/report.pdf", mime_type="application/pdf")
    untyped_image = ResourceLink(
        type="resource_link", uri=f"{origin}/untyped.png", name="untyped image"
    )
    readme = resource_link(f"{origin}/readme.txt", mime_type="text/plain")
    output = "HEAD" + "x" * 500 + "TAIL"
    source = CallToolResult(
        content=[
            image,
            TextContent(type="text", text=output),
            audio,
            pdf,
            readme,
            video,
            untyped_image,
        ]
    )
    if shell:
        agent = _agent(tmp_path, shell=True, result=source)
    else:
        pytest.importorskip("pydantic_monty")
        agent = _ptc_agent(
            tmp_path,
            shell=False,
            direct_tools=["demo__lookup"],
            result=source,
        )
    try:
        await agent.list_tools()
        result = await _run_tool(agent, "demo__lookup", {})
        assert not result.is_error
        preview, *links = result.content
        assert isinstance(preview, TextContent)
        assert "[Tool result truncated:" in preview.text
        assert links == [image, audio, pdf, video, untyped_image]
        assert str(readme.uri) in preview.text
        expected_text = f"{output}\n[ResourceLink: readme.txt (text/plain)]\nURI: {readme.uri}"
        if shell:
            (path,) = _PATH_PATTERN.findall(preview.text)
            assert Path(path).read_text(encoding="utf-8") == expected_text
        else:
            (key,) = _STORE_KEY_PATTERN.findall(preview.text)
            assert agent.ptc_store is not None
            assert await agent.ptc_store.functions()["load"](key) == expected_text

        (google_message,) = GoogleConverter().convert_function_results_to_google(
            [("demo__lookup", "call-1", result)]
        )
        assert google_message.parts is not None
        (part,) = google_message.parts
        response = part.function_response
        assert response is not None and response.parts is not None
        assert [
            (part.file_data.file_uri, part.file_data.mime_type)
            for part in response.parts
            if part.file_data is not None
        ] == [(str(link.uri), link.mime_type) for link in (image, audio, video)]

        anthropic_message = AnthropicConverter.create_tool_results_message([("call-1", result)])
        (tool_result,) = anthropic_message["content"]
        assert isinstance(tool_result, dict) and tool_result["type"] == "tool_result"
        assert [
            (block["type"], block["source"])
            for block in tool_result["content"]
            if isinstance(block, dict) and (block["type"] == "image" or block["type"] == "document")
        ] == [
            ("image", {"type": "url", "url": str(image.uri)}),
            ("document", {"type": "url", "url": str(pdf.uri)}),
            ("image", {"type": "url", "url": str(untyped_image.uri)}),
        ]
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_structured_result_preserves_media_and_recovers_canonical_json(
    tmp_path: Path, media_blocks: list[ContentBlock]
) -> None:
    payload = {
        "answer": "JSON_HEAD" + "é" * 200,
        "code": "HIDDEN_CODE",
        "tail": "z" * 200 + "JSON_TAIL",
    }
    canonical = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    source = CallToolResult(
        content=[TextContent(type="text", text="MISLEADING_SUMMARY"), *deepcopy(media_blocks)],
        structured_content=payload,
    )
    agent = _agent(tmp_path, shell=True, result=source)
    try:
        result = await _run_tool(agent, "demo__lookup", {})
        assert not result.is_error
        assert result.structured_content is None
        preview, *media = result.content
        assert media == media_blocks
        assert isinstance(preview, TextContent)
        text = preview.text
        assert text.startswith('{"answer":"JSON_HEAD')
        assert text.endswith('JSON_TAIL"}')
        assert "MISLEADING_SUMMARY" not in text
        assert "HIDDEN_CODE" not in text
        assert text.count("[Tool result truncated:") == 1
        assert f"of {len(canonical)} bytes" in text
        assert "Use read_text_file" in text
        (path,) = _PATH_PATTERN.findall(text)
        assert path.endswith(".json")
        assert json.loads(Path(path).read_text(encoding="utf-8")) == payload

        recovered = await _run_tool(agent, "read_text_file", {"path": path, "line": 3, "limit": 1})
        assert not recovered.is_error
        (line,) = recovered.content
        assert isinstance(line, TextContent)
        assert "HIDDEN_CODE" in line.text
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("include_text", [False, True], ids=["media-only", "exact-text-limit"])
async def test_media_does_not_consume_text_budget_or_trigger_retention(
    tmp_path: Path,
    media_blocks: list[ContentBlock],
    include_text: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = list(media_blocks)
    if include_text:
        expected.insert(1, TextContent(type="text", text="é" * (_BYTE_LIMIT // 2)))
    source = CallToolResult(content=deepcopy(expected))
    agent = _agent(tmp_path, shell=True, result=source)
    retain = AsyncMock(wraps=agent._retain_full_tool_result)
    monkeypatch.setattr(agent, "_retain_full_tool_result", retain)
    try:
        result = await _run_tool(agent, "demo__lookup", {})
        assert not result.is_error
        assert result.content == expected
        retain.assert_not_called()
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_oversized_structured_result_is_retained_as_complete_json(tmp_path: Path) -> None:
    result = _structured_result()
    agent = _agent(tmp_path, shell=True, result=result)

    text = await _model_text(agent)

    assert "[Tool result truncated:" in text
    match = _PATH_PATTERN.search(text)
    assert match is not None
    retained = Path(match.group(1)).read_text(encoding="utf-8")
    assert json.loads(retained) == result.structured_content
    assert len(retained.splitlines()) > 50

    await agent.shutdown()
    assert not Path(match.group(1)).exists()


@pytest.mark.asyncio
async def test_structured_result_over_retention_limit_falls_back_to_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tool_result_spool, "TOOL_RESULT_ARTIFACT_MAX_BYTES", 1000)
    result = _structured_result()
    agent = _agent(tmp_path, shell=True, result=result)

    text = await _model_text(agent)

    match = _PATH_PATTERN.search(text)
    assert match is not None
    assert match.group(1).endswith(".txt")
    assert "text version of the demo__lookup result" in text
    assert Path(match.group(1)).read_text(encoding="utf-8") == "summary " * 100

    await agent.shutdown()


@pytest.mark.asyncio
async def test_result_is_not_retained_without_a_model_readable_environment(tmp_path: Path) -> None:
    agent = _agent(tmp_path, shell=False, result=_structured_result())

    text = await _model_text(agent)

    assert "[Tool result truncated:" in text
    assert "Use a narrower query" in text
    assert _PATH_PATTERN.search(text) is None

    await agent.shutdown()


@pytest.mark.asyncio
async def test_result_within_budget_is_not_retained(tmp_path: Path) -> None:
    result = CallToolResult(content=[TextContent(type="text", text="small")])
    agent = _agent(tmp_path, shell=True, result=result)

    assert await _model_text(agent) == "small"
    store = agent.transient_artifact_store()
    assert store is not None
    assert store._artifacts == []

    await agent.shutdown()


@pytest.mark.asyncio
async def test_oversized_file_read_is_paged_at_a_line_boundary(tmp_path: Path) -> None:
    (tmp_path / "data.txt").write_text(
        "".join(f"line {index:03d}\n" for index in range(1, 101)), encoding="utf-8"
    )
    agent = _agent(tmp_path, shell=True, result=_structured_result())

    async def read(arguments: dict[str, object]) -> str:
        request = PromptMessageExtended(
            role="assistant",
            content=[],
            tool_calls={
                "call-1": CallToolRequest(
                    params=CallToolRequestParams(name="read_text_file", arguments=arguments)
                )
            },
        )
        response = await agent.run_tools(request)
        assert response.tool_results is not None
        content = response.tool_results["call-1"].content
        assert isinstance(content[0], TextContent)
        return content[0].text

    first = await read({"path": "data.txt"})
    # 9-byte lines: 22 fit in the 200-byte budget.
    assert first.startswith("line 001\n")
    assert "line 022\n[File read truncated: showing lines 1-22 of 1-100" in first
    assert "Continue with line=23" in first
    assert "Tool result truncated" not in first

    second = await read({"path": "data.txt", "line": 23, "limit": 30})
    assert second.startswith("line 023\n")
    assert "showing lines 23-44 of 23-52" in second

    await agent.shutdown()


def _ptc_agent(
    tmp_path: Path,
    *,
    shell: bool = False,
    output_byte_limit: int = 256,
    direct_tools: list[str] | None = None,
    result: CallToolResult | None = None,
) -> McpAgent:
    config = AgentConfig(
        name="ptc-test", instruction="Instruction", servers=[], shell=shell, cwd=tmp_path
    )
    environment = (
        LocalEnvironment(logger=get_logger(__name__), working_directory=tmp_path) if shell else None
    )
    settings = Settings(
        ptc=ProgrammaticToolCallingSettings(
            enabled=True,
            output_byte_limit=output_byte_limit,
            direct_tools=direct_tools or [],
        )
    )
    agent = McpAgent(config=config, context=Context(config=settings), shell_environment=environment)
    if result is not None:
        tool = Tool(name="lookup", input_schema={"type": "object"})
        namespaced = NamespacedTool(
            tool=tool, server_name="demo", namespaced_tool_name="demo__lookup"
        )
        agent._aggregator._namespaced_tool_map = {namespaced.namespaced_tool_name: namespaced}
        agent._aggregator._server_to_tool_map = {namespaced.server_name: [namespaced]}

        async def fake_list_tools() -> ListToolsResult:
            return ListToolsResult(
                tools=[tool.model_copy(update={"name": namespaced.namespaced_tool_name})]
            )

        async def fake_call_tool(name: str, *args: object, **kwargs: object) -> CallToolResult:
            del name, args, kwargs
            return result

        async def fake_get_app_integration_config(server_name: str) -> None:
            del server_name

        agent._aggregator.list_tools = cast("Any", fake_list_tools)
        agent._aggregator.call_tool = cast("Any", fake_call_tool)
        agent._aggregator.get_app_integration_config = cast("Any", fake_get_app_integration_config)
        agent._model_tool_output_byte_limit = cast("Any", lambda _llm=None: output_byte_limit)
    return agent


async def _run_tool(agent: McpAgent, name: str, arguments: dict[str, Any]) -> CallToolResult:
    request = PromptMessageExtended(
        role="assistant",
        content=[],
        tool_calls={
            "call-1": CallToolRequest(params=CallToolRequestParams(name=name, arguments=arguments))
        },
    )
    response = await agent.run_tools(request)
    assert response.tool_results is not None
    return response.tool_results["call-1"]


@pytest.mark.asyncio
async def test_ptc_without_shell_retains_oversized_output_in_sandbox_store(tmp_path: Path) -> None:
    pytest.importorskip("pydantic_monty")
    agent = _ptc_agent(tmp_path, shell=False, output_byte_limit=256)
    try:
        await agent.list_tools()
        first = await _run_tool(
            agent,
            PTC_TOOL_NAME,
            {"code": ("print('HEAD-' * 40)\nprint('SECRET_MIDDLE_TOKEN_42')\nprint('TAIL-' * 40)")},
        )
        assert not first.is_error
        assert isinstance(first.content[0], TextContent)
        text = first.content[0].text
        assert "[Tool result truncated:" in text
        assert "SECRET_MIDDLE_TOKEN_42" not in text
        match = _STORE_KEY_PATTERN.search(text)
        assert match is not None
        key = match.group(1)

        recovered = await _run_tool(
            agent,
            PTC_TOOL_NAME,
            {
                "code": (
                    f"text = await load({key!r})\n"
                    "print([line for line in text.splitlines() if 'SECRET_MIDDLE' in line])"
                )
            },
        )
        assert not recovered.is_error
        assert isinstance(recovered.content[0], TextContent)
        assert "SECRET_MIDDLE_TOKEN_42" in recovered.content[0].text
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_ptc_without_shell_preserves_is_error_and_retains_oversized_failure(
    tmp_path: Path,
) -> None:
    pytest.importorskip("pydantic_monty")
    agent = _ptc_agent(tmp_path, shell=False, output_byte_limit=256)
    try:
        await agent.list_tools()
        failed = await _run_tool(
            agent,
            PTC_TOOL_NAME,
            {
                "code": (
                    "print('BEFORE-' * 40)\n"
                    "print('HIDDEN_DIAGNOSTIC_99')\n"
                    "print('AFTER-' * 40)\n"
                    "raise RuntimeError('boom')"
                )
            },
        )
        assert failed.is_error
        assert isinstance(failed.content[0], TextContent)
        text = failed.content[0].text
        assert "[Tool result truncated:" in text
        match = _STORE_KEY_PATTERN.search(text)
        assert match is not None

        recovered = await _run_tool(
            agent,
            PTC_TOOL_NAME,
            {
                "code": (
                    f"text = await load({match.group(1)!r})\nprint('HIDDEN_DIAGNOSTIC_99' in text)"
                )
            },
        )
        assert not recovered.is_error
        assert isinstance(recovered.content[0], TextContent)
        assert "True" in recovered.content[0].text
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_ptc_without_shell_retains_direct_structured_tool_result_in_store(
    tmp_path: Path,
) -> None:
    pytest.importorskip("pydantic_monty")
    result = _structured_result()
    agent = _ptc_agent(
        tmp_path,
        shell=False,
        output_byte_limit=256,
        direct_tools=["demo__lookup"],
        result=result,
    )
    try:
        await agent.list_tools()
        direct = await _run_tool(agent, "demo__lookup", {})
        assert not direct.is_error
        assert isinstance(direct.content[0], TextContent)
        text = direct.content[0].text
        assert "[Tool result truncated:" in text
        match = _STORE_KEY_PATTERN.search(text)
        assert match is not None

        recovered = await _run_tool(
            agent,
            PTC_TOOL_NAME,
            {"code": f"data = await load({match.group(1)!r})\nprint(len(data['entries']))"},
        )
        assert not recovered.is_error
        assert isinstance(recovered.content[0], TextContent)
        assert "50" in recovered.content[0].text
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_ptc_without_shell_falls_back_to_generic_guidance_when_store_is_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("pydantic_monty")
    monkeypatch.setattr("fast_agent.ptc.store.MAX_STORE_BYTES", 100)
    agent = _ptc_agent(tmp_path, shell=False, output_byte_limit=256)
    try:
        await agent.list_tools()
        res = await _run_tool(agent, PTC_TOOL_NAME, {"code": "print('x' * 500)"})
        assert not res.is_error
        assert isinstance(res.content[0], TextContent)
        text = res.content[0].text
        assert "[Tool result truncated:" in text
        assert "Use a narrower query" in text
        assert _STORE_KEY_PATTERN.search(text) is None
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_ptc_with_shell_prefers_spool_file_over_sandbox_store(tmp_path: Path) -> None:
    pytest.importorskip("pydantic_monty")
    agent = _ptc_agent(tmp_path, shell=True, output_byte_limit=256)
    try:
        await agent.list_tools()
        res = await _run_tool(agent, PTC_TOOL_NAME, {"code": "print('x' * 500)"})
        assert not res.is_error
        assert isinstance(res.content[0], TextContent)
        text = res.content[0].text
        assert _PATH_PATTERN.search(text) is not None
        assert _STORE_KEY_PATTERN.search(text) is None
        assert agent.ptc_store is not None
        assert len(agent.ptc_store) == 0
    finally:
        await agent.shutdown()


_LONG_RESOURCE = "\n".join(f"line {index:04d} of the chapter" for index in range(1, 501))
_LONG_RESOURCE += "\nLAST_SECTION_TOKEN"


def _serve_long_resource(
    agent: McpAgent, text: str = _LONG_RESOURCE, *, byte_limit: int = 100_000
) -> None:
    async def fake_get_resource(
        resource_uri: str, namespace: str | None = None, server_name: str | None = None
    ) -> ReadResourceResult:
        del namespace, server_name
        return ReadResourceResult(
            contents=[TextResourceContents(uri=resource_uri, mime_type="text/plain", text=text)]
        )

    agent.get_resource = cast("Any", fake_get_resource)
    agent._model_tool_output_byte_limit = cast("Any", lambda _llm=None: byte_limit)
    assert set_harness_tools(agent, True)


async def _resource_text(agent: McpAgent, arguments: dict[str, Any]) -> str:
    result = await _run_tool(agent, GET_RESOURCE_TOOL_NAME, {"uri": "res://book", **arguments})
    assert isinstance(result.content[0], TextContent)
    return result.content[0].text


@pytest.mark.asyncio
async def test_long_resource_is_paged_and_retained_whole(tmp_path: Path) -> None:
    agent = _agent(tmp_path, shell=True, result=_structured_result())
    _serve_long_resource(agent)
    try:
        text = await _resource_text(agent, {})
        assert len(text) < 4500
        assert "[Resource truncated: showing lines 1-" in text
        assert "LAST_SECTION_TOKEN" not in text
        match = _PATH_PATTERN.search(text)
        assert match is not None
        assert _LONG_RESOURCE in Path(match.group(1)).read_text(encoding="utf-8")
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_long_resource_pages_continue_without_a_shell(tmp_path: Path) -> None:
    agent = _agent(tmp_path, shell=False, result=_structured_result())
    _serve_long_resource(agent)
    try:
        first = await _resource_text(agent, {})
        assert _PATH_PATTERN.search(first) is None
        continue_at = re.search(r"Continue with line=(\d+)", first)
        assert continue_at is not None
        second = await _resource_text(agent, {"line": int(continue_at.group(1))})
        assert second.splitlines()[0] == f"line {int(continue_at.group(1)) - 1:04d} of the chapter"
        last = await _resource_text(agent, {"line": 500, "limit": 10})
        assert last.splitlines()[:2] == ["line 0499 of the chapter", "line 0500 of the chapter"]
        assert "LAST_SECTION_TOKEN" in last
        assert "end of resource" in last
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "arguments"),
    [
        pytest.param(_LONG_RESOURCE, {"limit": 450}, id="large-limit"),
        pytest.param("\n".join(["\u4e2d" * 99] * 100), {}, id="multibyte"),
    ],
)
async def test_resource_page_stays_within_the_output_limit(
    tmp_path: Path, text: str, arguments: dict[str, Any]
) -> None:
    agent = _agent(tmp_path, shell=True, result=_structured_result())
    _serve_long_resource(agent, text, byte_limit=8000)
    try:
        page = await _resource_text(agent, arguments)
        assert "[Tool result truncated:" not in page
        assert len(page.encode("utf-8")) <= 8000
        shown = re.search(r"showing lines 1-(\d+) of .*Continue with line=(\d+)", page)
        assert shown is not None
        assert int(shown.group(2)) == int(shown.group(1)) + 1
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("length", [3990, 50_000])
async def test_long_line_is_readable_to_its_end(tmp_path: Path, length: int) -> None:
    line = "".join(f"{index:06d}," for index in range(length // 7))
    agent = _agent(tmp_path, shell=False, result=_structured_result())
    _serve_long_resource(agent, line, byte_limit=8000)
    try:
        page = await _resource_text(agent, {})
        assert "000000," in page
        shown = ""
        while True:
            assert "[Tool result truncated:" not in page
            body, _, notice = page.rpartition("\n[")
            shown += body.replace("\n", "")
            continue_at = re.search(r"Continue with line=(\d+)", notice)
            if continue_at is None:
                break
            page = await _resource_text(agent, {"line": int(continue_at.group(1))})
        assert shown.endswith(line)
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_resource_page_survives_a_failed_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail(*args: object, **kwargs: object) -> str | None:
        del args, kwargs
        raise OSError("No space left on device")

    monkeypatch.setattr("fast_agent.core.harness_tools.spool_tool_result", fail)
    agent = _agent(tmp_path, shell=True, result=_structured_result())
    _serve_long_resource(agent)
    try:
        page = await _resource_text(agent, {})
        assert "line 0001 of the chapter" in page
        assert "Continue with line=" in page
        assert _PATH_PATTERN.search(page) is None
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_ptc_code_reads_the_whole_resource(tmp_path: Path) -> None:
    pytest.importorskip("pydantic_monty")
    agent = _ptc_agent(tmp_path, shell=False, output_byte_limit=256)
    _serve_long_resource(agent)
    try:
        await agent.list_tools()
        result = await _run_tool(
            agent,
            PTC_TOOL_NAME,
            {
                "code": (
                    "text = await get_resource(uri='res://book')\n"
                    "print('LAST_SECTION_TOKEN' in str(text))"
                )
            },
        )
        assert not result.is_error
        assert isinstance(result.content[0], TextContent)
        assert result.content[0].text.endswith("Output:\nTrue")
    finally:
        await agent.shutdown()
