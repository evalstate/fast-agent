"""Public Responses Persistent beta. The service owns both the clock and the cutoff."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from mcp_types import TextContent

from fast_agent.constants import OPENAI_PERSISTENT_OUTPUT
from fast_agent.core.exceptions import ModelConfigError
from fast_agent.llm.reasoning_effort import PERSISTENT_REQUIREMENT
from fast_agent.types.llm_stop_reason import LlmStopReason

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mcp_types import ContentBlock

    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended

DEADLINE_EXCEEDED = "reasoning_deadline_exceeded"
DEADLINE_MESSAGE = "The OpenAI reasoning deadline expired. Send a new message to continue."
# These already have dedicated replay channels. Reference rather than duplicating
# encrypted reasoning, opaque checkpoints and potentially large assistant messages.
_REFERENCED = {"message", "reasoning", "compaction"}


def hosted_reasoning() -> dict[str, Any]:
    return {"experimental": {"persistent": {"deadline": "24h"}}}


def is_hosted_request(arguments: Mapping[str, Any]) -> bool:
    reasoning = arguments.get("reasoning")
    return (
        isinstance(reasoning, dict)
        and reasoning.get("experimental") == hosted_reasoning()["experimental"]
    )


def validate_persistent_overrides(metadata: dict[str, Any], *, hosted: bool) -> None:
    """Do not allow metadata (including SDK extra_body) to bypass the mode selector."""
    extra = metadata.get("extra_body")
    for source in (metadata, extra):
        if not isinstance(source, dict):
            continue
        reasoning = source.get("reasoning")
        if isinstance(reasoning, dict):
            experimental = reasoning.get("experimental")
            if reasoning.get("effort") == "persistent" or (
                isinstance(experimental, dict) and "persistent" in experimental
            ):
                raise ModelConfigError(
                    f"Select ?reasoning=persistent instead. {PERSISTENT_REQUIREMENT}"
                )
        tools = source.get("tools")
        if isinstance(tools, list) and any(
            isinstance(tool, dict) and tool.get("type") == "clock" for tool in tools
        ):
            raise ModelConfigError("The hosted clock is managed by public Persistent reasoning.")
        if not hosted:
            continue
        for key in ("conversation", "truncation", "multi_agent", "tools"):
            if key in source:
                raise ModelConfigError(f"Persistent reasoning cannot use a {key} override.")
        if source.get("store", False) is not False or source.get("background"):
            raise ModelConfigError(
                "Persistent reasoning requires store=false and foreground streaming."
            )
        if "include" in source and (source is extra or not isinstance(source["include"], list)):
            raise ModelConfigError("Set Persistent include as a list in metadata, not extra_body.")


def capture_output(output: list[Any]) -> list[ContentBlock]:
    """Keep native item order, including hosted work interleaved with local calls."""
    blocks: list[ContentBlock] = []
    for item in output:
        status = getattr(item, "status", None)
        # Only completed reasoning has a canonical encrypted-reasoning channel.
        reference = item.type in _REFERENCED and not (
            item.type == "reasoning" and status not in (None, "completed")
        )
        if reference and getattr(item, "id", None):
            payload = {"type": item.type, "id": item.id}
            if status:
                payload["status"] = status
        else:
            payload = item.model_dump(
                mode="json", by_alias=True, exclude_none=True, exclude_unset=True
            )
        blocks.append(TextContent(type="text", text=json.dumps(payload, separators=(",", ":"))))
    return blocks


def output_items(message: PromptMessageExtended) -> list[dict[str, Any]]:
    items = []
    for block in (message.channels or {}).get(OPENAI_PERSISTENT_OUTPUT, ()):
        if not isinstance(block, TextContent):
            continue
        item = json.loads(block.text)
        # Only replay server output. Never let a saved item introduce another
        # prompt or renew a deadline via a client-side configuration update.
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("type"), str)
            or item["type"] in ("configuration_update", "compaction_trigger")
            or item.get("role", "assistant") != "assistant"
        ):
            raise ModelConfigError("Invalid Persistent output item in Responses history.")
        items.append(item)
    return items


def replay_output(
    message: PromptMessageExtended,
    converted: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Reassemble the stateless input after normal conversion has restored tool IDs."""
    output = output_items(message)
    if not output:
        # A rejected late result has no model output. Never turn the local
        # deadline notice into a synthetic final answer on the next request.
        return [] if message.stop_reason == LlmStopReason.TIMEOUT else converted
    by_id = {item["id"]: item for item in converted if "id" in item}
    ordered = []
    for item in output:
        kind = item["type"]
        if kind in _REFERENCED:
            if ref := by_id.get(item.get("id")):
                item = {**ref, **item}
            elif not (
                (kind == "message" and "content" in item)
                or (kind == "reasoning" and item.get("encrypted_content"))
            ):
                continue
        if kind in ("function_call", "custom_tool_call") and item["call_id"] not in (
            message.tool_calls or {}
        ):
            # Duplicate or suppressed calls must not reappear as pending work.
            continue
        ordered.append(item)
    return ordered
