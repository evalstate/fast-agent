"""Keep Gemini signatures bound to their original parts across history rebuilds."""

from __future__ import annotations

from hashlib import sha256
from typing import TYPE_CHECKING, Literal

from google.genai import types
from mcp_types import TextContent
from pydantic import BaseModel, ConfigDict, ValidationError

from fast_agent.constants import GOOGLE_SIGNED_PARTS, REASONING

if TYPE_CHECKING:
    from fast_agent.types import PromptMessageExtended


_Kind = Literal["text", "call", "no_args", "empty", "signature"]


class _Slot(BaseModel):
    model_config = ConfigDict(ser_json_bytes="base64", val_json_bytes="base64")

    kind: _Kind
    thought: bool | None = None
    signature: bytes | None = None


class _Layout(BaseModel):
    parts: list[_Slot]
    digest: str


def _digest(parts: list[types.Part]) -> str:
    # A signature must never follow an edit to text, reasoning or tool arguments.
    payload = types.Content(parts=parts).model_dump_json(exclude_none=True)
    return sha256(payload.encode()).hexdigest()


def signed_layout(parts: list[types.Part]) -> TextContent:
    """Save only the layout and opaque signatures, not another copy of text or arguments."""
    slots = []
    for part in parts:
        kind: _Kind
        if part.function_call is not None:
            kind = "no_args" if part.function_call.args is None else "call"
        elif part.text:
            kind = "text"
        elif part.text == "":
            kind = "empty"
        else:
            kind = "signature"
        slots.append(_Slot(kind=kind, thought=part.thought, signature=part.thought_signature))
    layout = _Layout(parts=slots, digest=_digest(parts))
    return TextContent(type="text", text=layout.model_dump_json(exclude_none=True))


def restore_signed_parts(
    message: PromptMessageExtended, canonical: list[types.Part]
) -> list[types.Part]:
    """Reassemble a signed turn, falling back to ordinary conversion for edited/old history."""
    channels = message.channels or {}
    saved = channels.get(GOOGLE_SIGNED_PARTS)
    if not saved or len(saved) != 1 or not isinstance(saved[0], TextContent):
        return canonical

    visible = iter(part for part in canonical if part.function_call is None)
    calls = iter(part for part in canonical if part.function_call is not None)
    thoughts = iter(channels.get(REASONING, ()))
    restored = []
    try:
        layout = _Layout.model_validate_json(saved[0].text)
        for slot in layout.parts:
            if slot.kind in ("call", "no_args"):
                part = next(calls).model_copy()
                if slot.kind == "no_args":
                    call = part.function_call
                    if call is None or call.args:
                        return canonical
                    part.function_call = call.model_copy(update={"args": None})
            elif slot.kind == "text" and slot.thought:
                block = next(thoughts)
                if not isinstance(block, TextContent):
                    return canonical
                part = types.Part(text=block.text)
            elif slot.kind == "text":
                part = next(visible).model_copy()
            else:
                part = types.Part(text="" if slot.kind == "empty" else None)
            part.thought = slot.thought
            part.thought_signature = slot.signature
            restored.append(part)
    except (ValidationError, StopIteration):
        return canonical

    if any(next(items, None) is not None for items in (visible, calls, thoughts)):
        return canonical
    return restored if _digest(restored) == layout.digest else canonical
