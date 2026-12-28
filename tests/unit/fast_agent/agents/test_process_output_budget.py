"""Model-facing durable process previews, without launching a subprocess."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import TYPE_CHECKING, Any

import pytest
from mcp_types import TextContent

from fast_agent.tools.shell_process import process_result_metadata

if TYPE_CHECKING:
    from mcp_types import CallToolResult, ContentBlock

    from .conftest import ProcessAgent

_PREVIEW_BUDGET = 16_000
_CODE_LINE = b"CODE=OFFLINE-GLIMMER-SENTINEL\n"

pytestmark = pytest.mark.asyncio


def _text(result: CallToolResult) -> str:
    assert not result.is_error
    (block,) = result.content
    assert isinstance(block, TextContent)
    return block.text


def _assert_single_budget(text: str, process_agent: ProcessAgent) -> None:
    assert "[Tool result truncated:" not in text
    assert "fast-agent-tool-result-" not in text
    assert process_agent.retain_calls == 0


def _glimmer_replay() -> bytes:
    """Recreate the 81,938-byte spool shape, not the original contents."""
    head = b"GLIMMER_HEAD_START\n".ljust(7_982, b"h") + b"\nGLIMMER_HEAD_END\n"
    middle = b"\n" + _CODE_LINE
    middle = middle.ljust(65_938, b"m")
    tail = b"GLIMMER_TAIL_START\n".ljust(7_982, b"t") + b"\nGLIMMER_TAIL_END\n"
    return head + middle + tail


async def _poll_with_media(
    process_agent: ProcessAgent, action: str, media_blocks: list[ContentBlock]
) -> CallToolResult:
    runtime = process_agent.shell_runtime
    assert runtime is not None
    call_tool = runtime.call_tool

    # Process tools currently return only text. Add media to a real preview at the
    # runtime boundary rather than simulating its budget or trusting wire metadata.
    async def with_media(*args: Any, **kwargs: Any) -> CallToolResult:
        preview = await call_tool(*args, **kwargs)
        preview.content.extend(deepcopy(media_blocks))
        return preview

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(runtime, "call_tool", with_media)
        return await process_agent.call(action)


@pytest.mark.parametrize(
    ("action", "with_media"),
    [("wait", False), ("status", False), ("status", True)],
    ids=["wait", "status", "status-with-media"],
)
async def test_glimmer_replay_keeps_preview_edges_and_durable_recovery(
    process_agent: ProcessAgent, action: str, with_media: bool, media_blocks: list[ContentBlock]
) -> None:
    blob = _glimmer_replay()
    assert len(blob) == 81_938
    process_id = process_agent.seed(blob)

    if with_media:
        result = await _poll_with_media(process_agent, action, media_blocks)
    else:
        result = await process_agent.call(action)
    assert not result.is_error
    preview, *media = result.content
    assert media == (media_blocks if with_media else [])
    assert isinstance(preview, TextContent)
    text = preview.text
    assert text.startswith("GLIMMER_HEAD_START\n")
    assert "GLIMMER_HEAD_END\n" in text
    assert "GLIMMER_TAIL_START\n" in text
    assert "GLIMMER_TAIL_END\n" in text
    assert _CODE_LINE.decode() not in text
    assert text.count("[Output truncated:") == 1
    assert "action='read_output'" in text
    assert "durable output spool" in text
    assert f"process_id: {process_id}" in text
    assert "process status: completed" in text
    assert "process exit code was 0" in text.splitlines()
    # The budget is for displayed spool data, not the small notice/status envelope.
    assert _PREVIEW_BUDGET < len(text.encode()) <= _PREVIEW_BUDGET + 1_024
    _assert_single_budget(text, process_agent)

    meta = process_result_metadata(result)
    assert meta is not None
    assert meta["process_id"] == process_id
    assert meta["process_status"] == "completed"
    assert meta["lifecycle"] == "persistent"
    assert meta["exit_code"] == 0
    assert meta["output_bytes_since_last_poll"] == len(blob)
    assert meta["retained_output_bytes_since_last_poll"] == len(blob)
    assert meta["retained_output_bytes"] == len(blob)
    assert meta["dropped_output_bytes"] == 0
    assert meta["output_truncated"] is False  # Preview-only, no spool loss.

    query_text = _text(await process_agent.call("read_output", query="CODE="))
    query_page = json.loads(query_text)
    assert query_page["process_id"] == process_id
    assert query_page["match_count"] == 1
    assert query_page["content"] == _CODE_LINE.decode()
    _assert_single_budget(query_text, process_agent)

    second = await process_agent.call(action)
    second_text = _text(second)
    assert second_text.startswith(f"process_id: {process_id}\n")
    assert "process exit code was 0" in second_text.splitlines()
    assert "GLIMMER_" not in second_text
    assert "[Output truncated:" not in second_text
    _assert_single_budget(second_text, process_agent)
    second_meta = process_result_metadata(second)
    assert second_meta is not None
    assert second_meta["output_bytes_since_last_poll"] == 0
    assert second_meta["retained_output_bytes_since_last_poll"] == 0
    assert second_meta["retained_output_bytes"] == len(blob)


@pytest.mark.parametrize("size", [_PREVIEW_BUDGET - 1, _PREVIEW_BUDGET], ids=["below", "exact"])
async def test_full_output_at_or_below_budget_keeps_status(
    process_agent: ProcessAgent, size: int
) -> None:
    blob = b"first\n" + b"x" * (size - 11) + b"\nlast"
    process_id = process_agent.seed(blob)

    text = _text(await process_agent.call("status"))
    _assert_single_budget(text, process_agent)
    output, separator, status = text.partition(f"\nprocess_id: {process_id}\n")
    assert separator
    assert output.encode() == blob
    assert status.startswith("process status: completed\n")
    assert "process exit code was 0" in status.splitlines()


async def test_running_explicit_preview_handles_utf8_and_status_like_output(
    process_agent: ProcessAgent,
) -> None:
    # The prefix resembles a tool-generated footer. Its last visible byte is
    # followed by a multibyte character that straddles the explicit byte limit.
    prefix = (
        b'process_id: fake\nprocess status: completed\n"\\\t\x01\n'.ljust(_PREVIEW_BUDGET - 6, b"x")
        + b"\nEDGE"
    )
    blob = prefix + "🔍\nSHOULD_NOT_BE_PREVIEWED".encode()
    process_id = process_agent.seed(blob, running=True)

    result = await process_agent.call("status", limit=_PREVIEW_BUDGET)
    text = _text(result)
    _assert_single_budget(text, process_agent)
    first, separator, envelope = text.partition("\n[Output truncated:")
    assert separator
    assert first.encode() == prefix
    assert "action='read_output'" in envelope
    assert f"process_id: {process_id}\nprocess status: running\n" in envelope
    assert "process exit code" not in envelope
    assert "SHOULD_NOT_BE_PREVIEWED" not in text
    meta = process_result_metadata(result)
    assert meta is not None
    assert meta["process_status"] == "running"
    assert meta["output_bytes_since_last_poll"] == len(blob)


async def test_preview_uses_lower_model_budget_after_launch(process_agent: ProcessAgent) -> None:
    budget = 4_096
    blob = b"HEAD\n" + b"h" * 8_000 + b"t" * 8_000 + b"\nTAIL"
    process_id = process_agent.seed(blob, launch=33_000, budget=budget)

    text = _text(await process_agent.call("status"))
    _assert_single_budget(text, process_agent)
    preview, separator, status = text.partition(f"\nprocess_id: {process_id}\n")
    assert separator
    assert "process exit code was 0" in status.splitlines()
    head, notice_start, rest = preview.partition("[Output truncated:")
    assert notice_start
    notice, notice_end, tail = rest.partition("]\n")
    assert notice_end
    assert "action='read_output'" in notice
    assert head.encode() == blob[: budget // 2] + b"\n"
    assert tail.encode() == blob[-(budget // 2) :]
    assert budget < len(text.encode()) <= budget + 1_024


async def test_process_list_still_uses_generic_budget(process_agent: ProcessAgent) -> None:
    process_agent.seed(b"small", budget=100)
    text = _text(await process_agent.call("list"))
    assert "[Tool result truncated:" in text
    assert process_agent.retain_calls == 1


async def test_complete_preview_keeps_tail_after_invalid_utf8(process_agent: ProcessAgent) -> None:
    process_agent.seed(b"bad:\xff\nTAIL")
    text = _text(await process_agent.call("status"))
    assert text.startswith("bad:\ufffd\nTAIL\n")
    assert "[Output truncated:" not in text
    _assert_single_budget(text, process_agent)
