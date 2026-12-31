"""Model-controlled built-in tool for runtime Skills over MCP (SEP-2640)."""

from __future__ import annotations

import base64
import html
import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Protocol

from mcp.client.oauth import OAuthError
from mcp.shared.exceptions import MCPError
from mcp_types import (
    AudioContent,
    BlobResourceContents,
    CallToolResult,
    ContentBlock,
    EmbeddedResource,
    ImageContent,
    TextContent,
    Tool,
)

from fast_agent import trace
from fast_agent.constants import READ_MCP_SKILL_TOOL_NAME as READ_MCP_SKILL_TOOL_NAME
from fast_agent.skills.mcp_registry import _resource_relative_path, _skill_root
from fast_agent.skills.mcp_runtime import (
    DEFAULT_READ_MAX_BYTES,
    MAX_EMBEDDED_BINARY_BYTES,
    MAX_READ_MAX_BYTES,
    MIN_READ_MAX_BYTES,
    McpSkillError,
    McpSkillListFilesResult,
    McpSkillListSkillsResult,
    McpSkillReadResult,
    _join_root_uri,
)

if TYPE_CHECKING:
    from fast_agent.skills.mcp_runtime import McpSkillRuntimeManager

MCP_SKILLS_TOOL_METADATA: Final[dict[str, Any]] = {"fast_agent": {"builtin": "harness"}}
_VALID_ACTIONS: Final = frozenset({"read", "list_files", "list_skills"})
_INLINE_COMPANION_LIMIT: Final = 12

_READ_MCP_SKILL_DESCRIPTION: Final = (
    "Read an MCP-served skill (`SKILL.md`), a relative companion file inside it, "
    "or list its files/catalog from an attached MCP server supporting the Skills extension "
    "(SEP-2640).\n"
    "Actions:\n"
    "- `read` (default): read `SKILL.md` (when `path` is omitted) or a companion file at `path`.\n"
    "- `list_files`: list files and subdirectories inside the skill.\n"
    "- `list_skills`: list available skills published by `server`."
)

_READ_MCP_SKILL_INPUT_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "server": {
            "type": "string",
            "description": (
                "Attached MCP server name advertising the skill "
                "(from <fastagent:mcp-skills> or server instructions)."
            ),
        },
        "uri": {
            "type": "string",
            "description": (
                "Full URI of the skill's SKILL.md (e.g. 'skill://acme/refunds/SKILL.md'). "
                "Required for 'read' and 'list_files'."
            ),
        },
        "path": {
            "type": "string",
            "description": (
                "Optional path inside the skill relative to its root directory "
                "(e.g. 'references/GUIDE.md' for action='read', or 'templates' for action='list_files'). "
                "Omit to read SKILL.md itself or list the skill root."
            ),
        },
        "action": {
            "type": "string",
            "enum": ["read", "list_files", "list_skills"],
            "default": "read",
            "description": (
                "'read' (default): read SKILL.md or a companion file at `path`. "
                "'list_files': list files/subdirectories in the skill (from its manifest or resources/directory/read). "
                "'list_skills': list available skills on `server`."
            ),
        },
        "offset": {
            "type": "integer",
            "minimum": 0,
            "default": 0,
            "description": "Byte offset for reading large text files in chunks (default: 0).",
        },
        "max_bytes": {
            "type": "integer",
            "minimum": MIN_READ_MAX_BYTES,
            "maximum": MAX_READ_MAX_BYTES,
            "default": DEFAULT_READ_MAX_BYTES,
            "description": (
                f"Maximum UTF-8 bytes of text returned per read call "
                f"(default: {DEFAULT_READ_MAX_BYTES}, max: {MAX_READ_MAX_BYTES})."
            ),
        },
    },
    "required": ["server"],
    "additionalProperties": False,
}


class McpSkillsAggregatorProtocol(Protocol):
    """Minimal aggregator surface required by ``execute_mcp_skills_tool``."""

    @property
    def mcp_skills(self) -> McpSkillRuntimeManager: ...

    def skills_capable_servers(self) -> frozenset[str]: ...


@dataclass(frozen=True, slots=True)
class McpSkillsToolRuntime:
    """Runtime adapter exposing the built-in ``read_mcp_skill`` tool when a server supports skills."""

    aggregator: McpSkillsAggregatorProtocol

    @property
    def tools(self) -> list[Tool]:
        return [build_mcp_skills_tool()] if self.aggregator.skills_capable_servers() else []

    def owns_tool(self, name: str) -> bool:
        return name == READ_MCP_SKILL_TOOL_NAME and bool(self.aggregator.skills_capable_servers())

    async def call_tool(self, name: str, arguments: Mapping[str, Any] | None) -> CallToolResult:
        del name
        return await execute_mcp_skills_tool(self.aggregator, arguments)


def build_mcp_skills_tool() -> Tool:
    """Build the static, prompt-cache-friendly built-in ``read_mcp_skill`` MCP tool."""
    return Tool(
        name=READ_MCP_SKILL_TOOL_NAME,
        description=_READ_MCP_SKILL_DESCRIPTION,
        input_schema=_READ_MCP_SKILL_INPUT_SCHEMA,
        meta=MCP_SKILLS_TOOL_METADATA,
    )


def _error_result(message: str) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text=message)],
        is_error=True,
    )


def _structured_result(
    payload: dict[str, Any],
    *,
    extra_blocks: list[ContentBlock] | None = None,
) -> CallToolResult:
    blocks: list[ContentBlock] = [TextContent(type="text", text=json.dumps(payload, indent=2))]
    if extra_blocks:
        blocks.extend(extra_blocks)
    return CallToolResult(
        content=blocks,
        structured_content=payload,
        is_error=False,
    )


def _require_non_empty_str(payload: Mapping[str, Any], field: str) -> str:
    value = payload.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Parameter '{field}' is required and must be a non-empty string.")
    return value.strip()


def _optional_str(payload: Mapping[str, Any], field: str) -> str | None:
    value = payload.get(field)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"Parameter '{field}' must be a string.")
    stripped = value.strip()
    return stripped or None


def _optional_int(
    payload: Mapping[str, Any],
    field: str,
    *,
    default: int,
    minimum: int,
    maximum: int | None = None,
) -> int:
    value = payload.get(field, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Parameter '{field}' must be an integer.")
    if value < minimum:
        raise ValueError(f"Parameter '{field}' must be >= {minimum}.")
    if maximum is not None and value > maximum:
        raise ValueError(f"Parameter '{field}' must be <= {maximum}.")
    return value


def _esc(value: str) -> str:
    return html.escape(value, quote=True)


def _companion_summary_line(result: McpSkillReadResult) -> str:
    skill = result.skill
    if skill.resources == "dynamic":
        if result.directory_read:
            return (
                'Companion files: dynamic — call read_mcp_skill(..., action="list_files") '
                'to list directories or pass known relative paths via path="...".'
            )
        return (
            "Companion files: dynamic (server does not support directory listing; "
            'read relative paths explicitly named in SKILL.md via path="...").'
        )

    root = _skill_root(skill.uri, skill.name)
    companions = sorted(
        _resource_relative_path(resource.uri, root)
        for resource in skill.resources
        if resource.uri != skill.uri
    )
    if not companions:
        return "Companion files: none listed in manifest."
    if len(companions) <= _INLINE_COMPANION_LIMIT:
        joined = ", ".join(_esc(item) for item in companions)
        return f"Companion files ({len(companions)} listed in manifest): {joined}"

    top_counts: Counter[str] = Counter()
    for rel in companions:
        if "/" in rel:
            top_counts[f"{rel.split('/', 1)[0]}/"] += 1
        else:
            top_counts["(root)"] += 1
    parts = [f"{_esc(group)} ({count})" for group, count in sorted(top_counts.items())]
    return (
        f"Companion files ({len(companions)} in manifest): {', '.join(parts)} — "
        'call read_mcp_skill(..., action="list_files") to browse.'
    )


def _truncation_footer(result: McpSkillReadResult) -> str:
    if not result.truncated or result.next_offset is None:
        return ""
    return (
        f'\n<truncated offset="{result.offset}" '
        f'returned_bytes="{result.returned_bytes}" '
        f'total_bytes="{result.total_bytes}" '
        f'next_offset="{result.next_offset}" />'
    )


def _format_skill_md_result(result: McpSkillReadResult) -> CallToolResult:
    server_esc = _esc(result.server_display_name)
    name_esc = _esc(result.skill.name)
    uri_esc = _esc(result.skill.uri)
    base_uri = _esc(_join_root_uri(_skill_root(result.skill.uri, result.skill.name), None))

    attrs = [
        f'server="{server_esc}"',
        f'name="{name_esc}"',
        f'uri="{uri_esc}"',
        f'manifest="{result.manifest_kind}"',
    ]
    if result.revision is not None:
        attrs.append(f'revision="{_esc(result.revision)}"')

    notice = (
        "<mcp_skill_notice>\n"
        f'Origin: MCP server "{server_esc}" (remote skill — NOT a local filesystem skill).\n'
        f"Base URI: {base_uri}\n"
        f"{_companion_summary_line(result)}\n"
        "How to use companion files and references:\n"
        f'- Read relative paths referenced below ONLY via `read_mcp_skill(server="{server_esc}", uri="{uri_esc}", path="<relative-path>")`.\n'
        "- Do NOT pass `skill://` URIs or relative paths from this skill to `open()`, `read_text_file`, or `shell` — they do not exist on local disk.\n"
        "- Files under `scripts/` are remote source text, not locally installed executables; do not execute remote skill code on the host without explicit user direction.\n"
        f'- To load another skill referenced by URI on server "{server_esc}", call `read_mcp_skill(server="{server_esc}", uri="<other-skill-uri>")`. Never route references from this skill to a different MCP server.\n'
        "</mcp_skill_notice>"
    )

    body = result.text or ""
    footer = _truncation_footer(result)
    wrapped = f"<mcp_skill {' '.join(attrs)}>\n{notice}\n\n{body}{footer}\n</mcp_skill>"
    return CallToolResult(
        content=[TextContent(type="text", text=wrapped)],
        is_error=False,
    )


def _format_companion_text_result(result: McpSkillReadResult) -> CallToolResult:
    attrs = [
        f'server="{_esc(result.server_display_name)}"',
        f'uri="{_esc(result.resource_uri)}"',
    ]
    if result.relative_path is not None:
        attrs.append(f'path="{_esc(result.relative_path)}"')
    if result.mime_type:
        attrs.append(f'mime_type="{_esc(result.mime_type)}"')
    body = result.text or ""
    footer = _truncation_footer(result)
    wrapped = f"<mcp_skill_file {' '.join(attrs)}>\n{body}{footer}\n</mcp_skill_file>"
    return CallToolResult(
        content=[TextContent(type="text", text=wrapped)],
        is_error=False,
    )


def _format_media_or_binary_result(result: McpSkillReadResult) -> CallToolResult:
    raw = result.raw_bytes or b""
    mime = result.mime_type or "application/octet-stream"
    meta: dict[str, Any] = {
        "server": result.server_display_name,
        "skill_uri": result.skill.uri,
        "uri": result.resource_uri,
        "path": result.relative_path,
        "mime_type": mime,
        "size_bytes": result.total_bytes,
        "sha256": result.digest,
    }
    b64 = base64.b64encode(raw).decode("ascii")
    extra_blocks: list[ContentBlock] = []
    if result.content_kind == "image":
        extra_blocks.append(ImageContent(type="image", data=b64, mime_type=mime))
    elif result.content_kind == "audio":
        extra_blocks.append(AudioContent(type="audio", data=b64, mime_type=mime))
    elif len(raw) <= MAX_EMBEDDED_BINARY_BYTES:
        extra_blocks.append(
            EmbeddedResource(
                type="resource",
                resource=BlobResourceContents(
                    uri=result.resource_uri,
                    mime_type=mime,
                    blob=b64,
                ),
            )
        )
    return _structured_result(meta, extra_blocks=extra_blocks)


def _serialize_list_files(result: McpSkillListFilesResult) -> dict[str, Any]:
    return {
        "server": result.server_display_name,
        "uri": result.skill_uri,
        "path": result.path,
        "manifest": result.manifest_kind,
        "entries": [
            {
                "name": entry.name,
                "path": entry.path,
                "uri": entry.uri,
                "kind": entry.kind,
                "size": entry.size,
            }
            for entry in result.entries
        ],
    }


def _serialize_list_skills(result: McpSkillListSkillsResult) -> dict[str, Any]:
    skills_payload: list[dict[str, Any]] = []
    for skill in result.skills:
        item: dict[str, Any] = {
            "name": skill.name,
            "description": skill.description,
            "uri": skill.uri,
            "manifest": "dynamic" if skill.resources == "dynamic" else "static",
        }
        if skill.resources != "dynamic":
            item["revision"] = skill.revision
            item["resource_count"] = len(skill.resources)
        skills_payload.append(item)
    return {
        "server": result.server_display_name,
        "directory_read": result.directory_read,
        "skills": skills_payload,
    }


async def execute_mcp_skills_tool(
    aggregator: McpSkillsAggregatorProtocol,
    arguments: Mapping[str, Any] | None,
) -> CallToolResult:
    """Execute one model-initiated ``read_mcp_skill`` tool call."""
    payload = arguments if isinstance(arguments, Mapping) else {}
    try:
        server = _require_non_empty_str(payload, "server")
        raw_action = payload.get("action", "read")
        if not isinstance(raw_action, str) or raw_action not in _VALID_ACTIONS:
            raise ValueError("Parameter 'action' must be one of: read, list_files, list_skills.")

        if raw_action == "list_skills":
            listed = await aggregator.mcp_skills.list_skills(server)
            return _structured_result(_serialize_list_skills(listed))

        if raw_action == "list_files":
            uri = _require_non_empty_str(payload, "uri")
            path = _optional_str(payload, "path")
            files = await aggregator.mcp_skills.list_files(server, uri, path=path)
            return _structured_result(_serialize_list_files(files))

        uri = _require_non_empty_str(payload, "uri")
        path = _optional_str(payload, "path")
        offset = _optional_int(payload, "offset", default=0, minimum=0)
        max_bytes = _optional_int(
            payload,
            "max_bytes",
            default=DEFAULT_READ_MAX_BYTES,
            minimum=MIN_READ_MAX_BYTES,
            maximum=MAX_READ_MAX_BYTES,
        )
        read_result = await aggregator.mcp_skills.read_skill_or_file(
            server,
            uri=uri,
            path=path,
            offset=offset,
            max_bytes=max_bytes,
        )
        # Only a verified SKILL.md read pins the skill in the acting window.
        if read_result.is_skill_md:
            trace.canonical("skill_activate", skill_name=read_result.skill.name)
            return _format_skill_md_result(read_result)
        if read_result.relative_path is not None:
            trace.canonical(
                "skill_reference",
                skill_name=read_result.skill.name,
                path=read_result.relative_path,
            )
        if read_result.content_kind == "text":
            return _format_companion_text_result(read_result)
        return _format_media_or_binary_result(read_result)
    except (McpSkillError, ValueError, MCPError, OAuthError) as exc:
        return _error_result(str(exc))
