from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from mcp_types import Tool

from fast_agent.patch.errors import ApplyPatchError, InvalidHunkError, InvalidPatchError
from fast_agent.patch.parser import Hunk, parse_patch
from fast_agent.utils.tool_names import matches_tool_name

APPLY_PATCH_TOOL_NAME: Final = "apply_patch"
APPLY_PATCH_INPUT_FIELD: Final = "input"
APPLY_PATCH_TOOL_DESCRIPTION: Final = (
    "Use the `apply_patch` tool to edit files. "
    "This is a FREEFORM tool, so do not wrap the patch in JSON."
)
OPENAI_RESPONSES_CUSTOM_TOOL_META_KEY: Final = "fast-agent/openai.responses_custom_tool"
APPLY_PATCH_LARK_GRAMMAR: Final = """start: begin_patch hunk+ end_patch
begin_patch: \"*** Begin Patch\" LF
end_patch: \"*** End Patch\" LF?

hunk: add_hunk | delete_hunk | update_hunk
add_hunk: \"*** Add File: \" filename LF add_line+
delete_hunk: \"*** Delete File: \" filename LF
update_hunk: \"*** Update File: \" filename LF change_move? change?

filename: /(.+)/
add_line: \"+\" /(.*)/ LF -> line

change_move: \"*** Move to: \" filename LF
change: (change_context | change_line)+ eof_line?
change_context: (\"@@\" | \"@@ \" /(.+)/) LF
change_line: (\"+\" | \"-\" | \" \" ) /(.*)/ LF
eof_line: \"*** End of File\" LF

%import common.LF
"""


def build_apply_patch_tool() -> Tool:
    """Return the shared ``apply_patch`` tool definition."""
    return Tool(
        name=APPLY_PATCH_TOOL_NAME,
        description=APPLY_PATCH_TOOL_DESCRIPTION,
        input_schema={
            "type": "object",
            "properties": {
                APPLY_PATCH_INPUT_FIELD: {
                    "type": "string",
                    "description": (
                        "Patch text in apply_patch format beginning with "
                        "'*** Begin Patch' and ending with '*** End Patch'."
                    ),
                }
            },
            "required": [APPLY_PATCH_INPUT_FIELD],
            "additionalProperties": False,
        },
        _meta={
            OPENAI_RESPONSES_CUSTOM_TOOL_META_KEY: {
                "type": "custom",
                "format": {
                    "type": "grammar",
                    "syntax": "lark",
                    "definition": APPLY_PATCH_LARK_GRAMMAR,
                },
            }
        },
    )


def is_apply_patch_tool_name(tool_name: str | None) -> bool:
    return matches_tool_name(tool_name, APPLY_PATCH_TOOL_NAME)


def extract_apply_patch_input(arguments: Mapping[str, Any] | None) -> str | None:
    if not isinstance(arguments, Mapping):
        return None
    raw_input = arguments.get(APPLY_PATCH_INPUT_FIELD)
    if not isinstance(raw_input, str):
        return None
    stripped = raw_input.strip()
    return stripped or None


def parse_patch_hunks(patch_text: str) -> list[Hunk]:
    """Parse once for execution and tracing, preserving the patch tool's diagnostics."""
    try:
        return parse_patch(patch_text).hunks
    except InvalidPatchError as exc:
        raise ApplyPatchError(f"Invalid patch: {exc}") from exc
    except InvalidHunkError as exc:
        raise ApplyPatchError(
            f"Invalid patch hunk on line {exc.line_number}: {exc.message}"
        ) from exc


def get_openai_responses_custom_tool_payload(tool: Tool) -> dict[str, Any] | None:
    """Return None only when the tool has no explicit Responses custom declaration."""
    meta = tool.meta
    if meta is None or OPENAI_RESPONSES_CUSTOM_TOOL_META_KEY not in meta:
        return None

    spec = meta[OPENAI_RESPONSES_CUSTOM_TOOL_META_KEY]
    error = f"Invalid OpenAI Responses custom tool {tool.name!r}"
    if not isinstance(spec, Mapping) or spec.get("type") != "custom":
        raise ValueError(f"{error}: expected a declaration with type 'custom'")

    fmt = spec.get("format")
    if not isinstance(fmt, Mapping) or fmt.get("type") not in ("text", "grammar"):
        raise ValueError(f"{error}: format.type must be 'text' or 'grammar'")

    if fmt["type"] == "text":
        if fmt.keys() != {"type"}:
            raise ValueError(f"{error}: text format accepts only 'type'")
    else:
        if fmt.get("syntax") not in ("lark", "regex"):
            raise ValueError(f"{error}: grammar syntax must be 'lark' or 'regex'")
        definition = fmt.get("definition")
        if not isinstance(definition, str) or not definition.strip():
            raise ValueError(f"{error}: grammar definition must be a non-empty string")
        if fmt.keys() != {"type", "syntax", "definition"}:
            raise ValueError(f"{error}: unexpected grammar format fields")

    return {
        "type": "custom",
        "name": tool.name,
        "description": tool.description or "",
        "format": dict(fmt),
    }
