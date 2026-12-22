"""Trace local converter decisions without retaining provider payloads."""

from typing import Literal

from mcp_types import (
    AudioContent,
    BlobResourceContents,
    EmbeddedResource,
    ImageContent,
    ResourceLink,
)

from fast_agent.trace import runtime as trace
from fast_agent.trace.mapping import media_observation


def record_converter_media(
    block: object,
    *,
    converter: str,
    action: Literal["omitted", "placeholder"],
    reason: str,
    slot: int,
    placeholder_slot: int | None = None,
) -> None:
    """Record only observed losses of direct media, embedded bytes, or media links.

    Slots are local to the converter's content list, not positions in the final
    wire request. The source occurrence may not be known at this boundary.
    """
    if isinstance(block, AudioContent):
        input_kind = "audio_content"
    elif isinstance(block, ImageContent):
        input_kind = "image_content"
    elif isinstance(block, EmbeddedResource) and isinstance(block.resource, BlobResourceContents):
        input_kind = "embedded_resource"
    elif isinstance(block, ResourceLink) and block.mime_type:
        input_kind = "resource_link"
    else:
        return

    if not trace.enabled():
        return

    from fast_agent.llm.usage_tracking import current_inference
    from fast_agent.mcp.mime_utils import is_text_mime_type

    request = current_inference()
    if request is None or request.response_id is None or request.withhold_media:
        return

    observed = media_observation(block)
    assert observed is not None
    media_type = observed.get("mime_type")
    is_image = isinstance(media_type, str) and media_type.startswith("image/")
    if input_kind == "resource_link" and (
        not isinstance(media_type, str) or (not is_image and is_text_mime_type(media_type))
    ):
        return

    if input_kind == "image_content" or (
        input_kind in ("embedded_resource", "resource_link") and is_image
    ):
        request.converter_image_losses += 1

    before = {
        key: observed[key]
        for key in ("source_kind", "size_bytes", "source", "retention")
        if key in observed
    }
    if media_type is not None:
        before["media_type"] = media_type

    decision: dict[str, object] = {
        "slot": slot,
        "input_kind": input_kind,
        "action": action,
        "reason": reason,
        "before": before,
    }
    if placeholder_slot is not None:
        decision["placeholder_slot"] = placeholder_slot

    trace.note(
        "model.input_transform",
        stage="converter",
        media_version=1,
        phase="prepared",
        coverage="partial",
        converter=converter,
        slot_scope="converter_content",
        request_id=request.request_id,
        attempt=request.attempt,
        response_id=request.response_id,
        decisions=[decision],
    )
