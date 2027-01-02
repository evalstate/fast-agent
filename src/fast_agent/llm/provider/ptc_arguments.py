"""Request-local handling of raw arguments for the literal-enabled PTC tool."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any, Literal

from fast_agent.mcp.prompt_serialization import unique_json_object
from fast_agent.ptc.prompt import PTC_TOOL_NAME

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mcp_types import Tool


type LiteralToolMatch = Literal["exact", "casefold"]


def literal_tool_match(tools: Iterable[Tool] | None) -> LiteralToolMatch | None:
    """Mirror plan_tool_calls: exact names win, only unique casefolds are corrected."""
    enabled = False
    ambiguous = False
    for tool in tools or ():
        if tool.name == PTC_TOOL_NAME:
            enabled = (tool.meta or {}).get("literal_blocks") is True
        elif tool.name.casefold() == PTC_TOOL_NAME:
            ambiguous = True
    if not enabled:
        return None
    return "exact" if ambiguous else "casefold"


def is_literal_call(name: str, match: LiteralToolMatch | None) -> bool:
    if match == "casefold":
        return name.casefold() == PTC_TOOL_NAME
    return match == "exact" and name == PTC_TOOL_NAME


_SURROGATE = re.compile(r"[\ud800-\udfff]")


def invalid_literal_text(value: object) -> bool:
    """Check decoded strings, including keys, without another encoding of the payload."""
    if isinstance(value, str):
        return not value.isascii() and _SURROGATE.search(value) is not None
    if isinstance(value, dict):
        return any(invalid_literal_text(k) or invalid_literal_text(v) for k, v in value.items())
    if isinstance(value, list):
        return any(invalid_literal_text(item) for item in value)
    return False


def parse_literal_arguments(raw: object) -> dict[str, Any]:
    """Never run a partial program or silently take the last duplicate member.

    Pass an invalid envelope to the runtime on failure so the model gets a normal
    tool error, without copying potentially sensitive input into diagnostics.
    """
    if not isinstance(raw, str):
        return {}
    try:
        arguments = json.loads(raw, object_pairs_hook=unique_json_object)
        if not isinstance(arguments, dict) or invalid_literal_text(arguments):
            return {}
    except (ValueError, RecursionError):
        return {}
    return arguments
