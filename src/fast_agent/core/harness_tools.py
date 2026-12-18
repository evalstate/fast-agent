"""Opt-in model tools for inspecting the fast-agent harness."""

from __future__ import annotations

import base64

from fastmcp.tools import ToolResult
from mcp_types import (
    BlobResourceContents,
    CallToolResult,
    ContentBlock,
    ImageContent,
    ReadResourceResult,
    TextResourceContents,
)

from fast_agent.agents.tool_agent import ToolAgent
from fast_agent.core.exceptions import AgentConfigError
from fast_agent.core.internal_resources import read_internal_resource
from fast_agent.mcp.helpers.content_helpers import get_text, text_content
from fast_agent.mcp.mime_utils import is_image_mime_type
from fast_agent.mcp.tool_result_spool import spool_tool_result
from fast_agent.ptc.vocabulary import PtcBuiltinNameReserver
from fast_agent.tools.function_tool_loader import build_default_function_tool
from fast_agent.tools.invocation_context import (
    get_local_tool_invocation_context,
    is_programmatic_tool_call,
)

SLASH_COMMAND_TOOL_NAME = "slash_command"
GET_RESOURCE_TOOL_NAME = "get_resource"
HARNESS_TOOL_NAMES = frozenset({SLASH_COMMAND_TOOL_NAME, GET_RESOURCE_TOOL_NAME})
RESOURCE_PAGE_CHARS = 4000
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


def _resource_text(result: ReadResourceResult) -> str:
    lines: list[str] = []
    for index, content in enumerate(result.contents, start=1):
        if isinstance(content, TextResourceContents):
            lines.extend((f"[{index}] text ({content.mime_type or 'unknown'})", content.text))
        elif isinstance(content, BlobResourceContents):
            try:
                decoded = base64.b64decode(content.blob)
                preview = decoded[:400].decode("utf-8", errors="replace")
            except (ValueError, TypeError):
                preview = "<binary blob>"
            lines.extend(
                (
                    f"[{index}] blob ({content.mime_type or 'unknown'}, {len(content.blob)} b64 chars)",
                    preview,
                )
            )
        elif text := get_text(content):
            lines.extend((f"[{index}] content", text))
    return "\n".join(lines).strip()


def _resource_content(result: ReadResourceResult) -> list[ContentBlock]:
    """Return images as viewable media and everything else as a text rendering."""
    images: list[ContentBlock] = []
    others: list[TextResourceContents | BlobResourceContents] = []
    for content in result.contents:
        mime_type = content.mime_type
        if (
            isinstance(content, BlobResourceContents)
            and mime_type is not None
            and is_image_mime_type(mime_type)
        ):
            images.append(text_content(f"Image resource {content.uri} ({mime_type}):"))
            images.append(ImageContent(type="image", data=content.blob, mime_type=mime_type))
        else:
            others.append(content)
    if not others:
        return images
    rest = result.model_copy(update={"contents": others})
    return [text_content(_resource_text(rest)), *images]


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
    return _resource_content(result)


def _page_text(text: str, line: int | None, limit: int | None) -> tuple[str, bool]:
    """Return whole lines from ``line``, and whether lines remain after them.

    Without ``limit`` the page stops before RESOURCE_PAGE_CHARS, keeping at least one line.
    """
    lines = text.split("\n")
    start = max(line or 1, 1)
    if start > len(lines):
        return f"[Resource has {len(lines)} lines; line={start} is past the end.]", False
    window = lines[start - 1 :]
    if limit is not None:
        window = window[: max(limit, 1)]
    kept: list[str] = []
    used = 0
    for item in window:
        if limit is None and kept and used + len(item) + 1 > RESOURCE_PAGE_CHARS:
            break
        kept.append(item)
        used += len(item) + 1
    end = start + len(kept) - 1
    if start == 1 and end == len(lines):
        return text, False
    more = end < len(lines)
    notice = (
        f"[Resource truncated: showing lines {start}-{end} of {len(lines)} "
        f"({used} of {len(text)} characters). Continue with line={end + 1}, "
        "or pass line and limit for a range.]"
        if more
        else f"[Showing lines {start}-{end} of {len(lines)}: end of resource.]"
    )
    return "\n".join(kept) + "\n" + notice, more


async def _paged_resource(
    agent: ToolAgent,
    content: list[ContentBlock],
    line: int | None,
    limit: int | None,
) -> list[ContentBlock]:
    """Page the text block for the model; spool the whole text when the first page is cut."""
    text = get_text(content[0]) if content else None
    if text is None:
        return content
    page, more = _page_text(text, line, limit)
    if more and line is None and (store := agent.transient_artifact_store()) is not None:
        whole = CallToolResult(content=[text_content(text)])
        if notice := await spool_tool_result(store, whole, tool_name=GET_RESOURCE_TOOL_NAME):
            page = f"{page}\n{notice}"
    return [text_content(page), *content[1:]]


def _is_programmatic_call() -> bool:
    invocation = get_local_tool_invocation_context()
    return invocation is not None and is_programmatic_tool_call(invocation.tool_use_id)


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

    async def get_resource(
        uri: str,
        server_name: str | None = None,
        line: int | None = None,
        limit: int | None = None,
    ) -> ToolResult:
        content = await _read_resource(agent, uri, server_name)
        # Bundled docs stay whole. Sandbox code filters text before printing, so it gets
        # the whole resource by default.
        if not uri.startswith("internal://") and (
            line is not None or limit is not None or not _is_programmatic_call()
        ):
            content = await _paged_resource(agent, content, line, limit)
        return ToolResult(content=content)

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
                    "Image resources are returned as images. Long MCP resource text is returned "
                    "a page at a time: pass `line` (1-based) and optionally `limit` to read on."
                ),
                metadata=HARNESS_TOOL_METADATA,
            )
        )
    return True
