"""Opt-in model tools for inspecting the fast-agent harness."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlparse

from fastmcp.tools import ToolResult
from mcp_types import (
    BlobResourceContents,
    ContentBlock,
    ReadResourceResult,
    TextResourceContents,
)

from fast_agent.agents.tool_agent import ToolAgent
from fast_agent.core.exceptions import AgentConfigError
from fast_agent.core.internal_resources import read_internal_resource
from fast_agent.mcp.helpers.content_helpers import text_content
from fast_agent.mcp.mime_utils import (
    guess_mime_type,
    is_text_mime_type,
    is_utf8_text,
    normalize_mime_type,
)
from fast_agent.ptc.vocabulary import PtcBuiltinNameReserver
from fast_agent.tools.function_tool_loader import build_default_function_tool

if TYPE_CHECKING:
    from fast_agent.llm.model_info import ModelInfo

SLASH_COMMAND_TOOL_NAME = "slash_command"
GET_RESOURCE_TOOL_NAME = "get_resource"
HARNESS_TOOL_NAMES = frozenset({SLASH_COMMAND_TOOL_NAME, GET_RESOURCE_TOOL_NAME})
HARNESS_TOOL_METADATA = {
    "fast_agent": {
        "builtin": "harness",
        "inherit_to_clone": False,
    }
}
# slash_command is control plane: it can change the agent's own tools, which programmatic tool
# calling code cannot see until its next run, so it stays directly callable under PTC.
_SLASH_COMMAND_METADATA = {
    "fast_agent": {
        **HARNESS_TOOL_METADATA["fast_agent"],
        "ptc": {"expose": "direct"},
    }
}
_HARNESS_METADATA = {
    SLASH_COMMAND_TOOL_NAME: _SLASH_COMMAND_METADATA,
    GET_RESOURCE_TOOL_NAME: HARNESS_TOOL_METADATA,
}


def _is_harness_tool(agent: ToolAgent, name: str) -> bool:
    tool = agent._execution_tools.get(name)
    return tool is not None and tool.meta == _HARNESS_METADATA[name]


def harness_tools_enabled(agent: object) -> bool:
    return isinstance(agent, ToolAgent) and all(
        _is_harness_tool(agent, name) for name in HARNESS_TOOL_NAMES
    )


def _blob_mime_type(content: BlobResourceContents, data: bytes) -> str:
    mime_type = normalize_mime_type(content.mime_type) or guess_mime_type(str(content.uri))
    if mime_type == "application/octet-stream" and is_utf8_text(data):
        return "text/plain"
    return mime_type


def _media_blocks(
    uri: str, data: bytes, mime_type: str, model_info: ModelInfo | None
) -> list[ContentBlock]:
    """Return a labelled media block; raise ValueError if the model cannot take it."""
    # Loads Pillow, so keep it off the startup path.
    from fast_agent.tools.attach_media import (
        build_attach_media_from_bytes,
        is_provider_fetchable_uri,
    )

    # Some providers fetch a web URI themselves and ignore the data sent with it.
    source = (
        (Path(urlparse(uri).path).name or "resource") if is_provider_fetchable_uri(uri) else uri
    )
    attached = build_attach_media_from_bytes(
        source=source, data=data, mime_type=mime_type, model_info=model_info
    )
    return [text_content(f"Media resource {uri} ({attached.mime_type}):"), attached.block]


def _resource_content(
    result: ReadResourceResult,
    model_info: ModelInfo | None,
    *,
    max_chars: int = 4000,
) -> list[ContentBlock]:
    """Return a bounded text rendering, then the media the current model accepts."""
    lines: list[str] = []
    media: list[ContentBlock] = []
    for index, content in enumerate(result.contents, start=1):
        if isinstance(content, TextResourceContents):
            lines.extend((f"[{index}] text ({content.mime_type or 'unknown'})", content.text))
            continue
        mime_type = content.mime_type or "unknown"
        size = f"{len(content.blob)} b64 chars"
        try:
            data = base64.b64decode(content.blob)
            size = f"{len(data)} bytes"
            mime_type = _blob_mime_type(content, data)
            if is_text_mime_type(mime_type):
                text = data.decode("utf-8", errors="replace")
                lines.extend((f"[{index}] text ({mime_type})", text))
            else:
                media.extend(_media_blocks(str(content.uri), data, mime_type, model_info))
        except ValueError as exc:
            reason = str(exc).removeprefix("Error: ")
            lines.extend((f"[{index}] blob ({mime_type}, {size})", f"Not shown: {reason}"))
    if not lines:
        return media
    rendered = "\n".join(lines).strip()
    if len(rendered) > max_chars:
        rendered = rendered[: max_chars - 1] + "…\n[truncated]"
    return [text_content(rendered), *media]


async def _read_resource(
    agent: ToolAgent, uri: str, server_name: str | None = None
) -> list[ContentBlock]:
    if uri.startswith("internal://"):
        return [text_content(read_internal_resource(uri))]
    # Model reads honour the agent's resources: filter; host get_resource stays unfiltered.
    from fast_agent.agents.mcp_agent import McpAgent

    result = (
        await agent.get_model_resource(uri, server_name)
        if isinstance(agent, McpAgent)
        else await agent.get_resource(resource_uri=uri, namespace=server_name)
    )
    return _resource_content(result, agent.llm.model_info if agent.llm else None)


def set_harness_tools(agent: object, enabled: bool | None = None) -> bool:
    """Enable or disable built-in harness tools on a compatible agent."""
    if not isinstance(agent, ToolAgent):
        return False
    if enabled is None:
        enabled = agent.config.harness_tools

    if not enabled or agent.config.tool_only:
        agent.config.harness_tools = enabled
        for name in HARNESS_TOOL_NAMES:
            if _is_harness_tool(agent, name):
                agent.remove_tool(name)
        return False

    for name in HARNESS_TOOL_NAMES:
        existing = agent._execution_tools.get(name)
        if existing is not None and not _is_harness_tool(agent, name):
            if isinstance(agent, PtcBuiltinNameReserver) and agent.reserve_ptc_builtin_name(name):
                continue
            raise AgentConfigError(f"Tool name '{name}' is reserved by fast-agent")

    agent.config.harness_tools = True
    skill_source_overrides: dict[str, str] = {}

    async def slash_command(command: str) -> str:
        # Load command handlers only when used, keeping them off the startup path.
        from fast_agent.commands.harness import execute_harness_command

        return await execute_harness_command(
            agent,
            command,
            skill_source_overrides=skill_source_overrides,
        )

    async def get_resource(uri: str, server_name: str | None = None) -> ToolResult:
        return ToolResult(content=await _read_resource(agent, uri, server_name))

    if not _is_harness_tool(agent, SLASH_COMMAND_TOOL_NAME):
        agent.add_tool(
            build_default_function_tool(
                slash_command,
                name=SLASH_COMMAND_TOOL_NAME,
                description=(
                    "Execute an allow-listed fast-agent slash command, including model-managed "
                    "MCP servers and skills. "
                    "Use `/commands` for help or `/commands --json` for the machine-readable "
                    "command surface."
                ),
                metadata=_SLASH_COMMAND_METADATA,
            )
        )
    if not _is_harness_tool(agent, GET_RESOURCE_TOOL_NAME):
        agent.add_tool(
            build_default_function_tool(
                get_resource,
                name=GET_RESOURCE_TOOL_NAME,
                description=(
                    "Read a bundled `internal://` resource or an attached MCP resource by URI. "
                    "Images, PDFs, audio and video are returned as media when the current model "
                    "accepts them."
                ),
                metadata=HARNESS_TOOL_METADATA,
            )
        )
    return True
