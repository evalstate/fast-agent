"""
SkillReader - Read skill files for non-ACP contexts.

This provides a dedicated 'read_skill' tool for reading SKILL.md files and
associated resources when not running in an ACP context (where read_text_file
is provided by ACPFilesystemRuntime).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from mcp_types import CallToolResult, TextContent, Tool

from fast_agent import trace
from fast_agent.tools.filesystem_tool_args import (
    coerce_required_string_argument,
    coerce_tool_arguments,
)
from fast_agent.tools.tool_sources import SKILL_TOOL_SOURCE, set_tool_source

if TYPE_CHECKING:
    from fast_agent.skills.registry import SkillManifest

READ_SKILL_TOOL_NAME = "read_skill"


class SkillReader:
    """Provides the read_skill tool for reading skill files in non-ACP contexts."""

    def __init__(
        self,
        skill_manifests: list[SkillManifest],
        logger,
    ) -> None:
        """
        Initialize the skill reader.

        Args:
            skill_manifests: List of available skill manifests (for path validation)
            logger: Logger instance for debugging
        """
        self._skill_manifests = skill_manifests
        self._logger = logger

        self._skills_by_root = {
            manifest.path.parent.resolve(): manifest
            for manifest in skill_manifests
            if manifest.path
        }

        self._tool = set_tool_source(
            Tool(
                name=READ_SKILL_TOOL_NAME,
                description=(
                    "Read a skill's SKILL.md file or associated resources. "
                    "Use this to load skill instructions before using the skill."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Absolute path to the file to read (from the <location> in available_skills)",
                        }
                    },
                    "required": ["path"],
                    "additionalProperties": False,
                },
            ),
            SKILL_TOOL_SOURCE,
        )

    @property
    def tool(self) -> Tool:
        """Get the read_skill tool definition."""
        return self._tool

    @property
    def enabled(self) -> bool:
        """Whether the skill reader is enabled (has skills available)."""
        return bool(self._skill_manifests)

    async def execute(self, arguments: dict[str, Any] | None = None) -> CallToolResult:
        """Read a skill file."""
        target = self._validated_skill_path(arguments)
        if isinstance(target, CallToolResult):
            return target

        path, manifest, relative = target
        try:
            content = path.read_text(encoding="utf-8")
            self._logger.debug(f"Read skill file: {path} ({len(content)} bytes)")
        except Exception as exc:
            self._logger.error(f"Failed to read skill file: {exc}")
            return _text_result(f"Error reading file: {exc}", is_error=True)

        if relative == Path(manifest.path.name):
            trace.canonical("skill_activate", skill_name=manifest.name)
        else:
            trace.canonical("skill_reference", skill_name=manifest.name, path=relative.as_posix())
        return _text_result(content, is_error=False)

    def _validated_skill_path(
        self,
        arguments: dict[str, Any] | None,
    ) -> tuple[Path, SkillManifest, Path] | CallToolResult:
        try:
            payload = {} if arguments is None else coerce_tool_arguments(arguments)
            path_str = coerce_required_string_argument(
                payload.get("path"),
                "path",
                strip=True,
            )
        except ValueError as exc:
            return _text_result(str(exc), is_error=True)

        path = Path(path_str)
        if not path.is_absolute():
            return _text_result(
                "Path must be absolute. Use the path from <location> in available_skills.",
                is_error=True,
            )

        # Use the closest registered root for both access control and attribution.
        resolved = path.resolve()
        for root in (resolved, *resolved.parents):
            if root in self._skills_by_root:
                break
        else:
            return _text_result(
                f"Access denied: {path} is not within an allowed skill directory.", is_error=True
            )
        if not path.exists():
            return _text_result(f"File not found: {path}", is_error=True)
        if not path.is_file():
            return _text_result(f"Path is not a file: {path}", is_error=True)
        return resolved, self._skills_by_root[root], resolved.relative_to(root)


def _text_result(text: str, *, is_error: bool) -> CallToolResult:
    return CallToolResult(
        is_error=is_error,
        content=[TextContent(type="text", text=text)],
    )
