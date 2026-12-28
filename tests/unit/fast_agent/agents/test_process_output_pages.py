"""Offline model-facing contracts for process read_output pages."""

from __future__ import annotations

import json
import shlex
import sys
from typing import TYPE_CHECKING, Any

import pytest
from mcp_types import CallToolResult, TextContent

from fast_agent.tools.shell_process import process_result_metadata

if TYPE_CHECKING:
    from .conftest import ProcessAgent

pytestmark = pytest.mark.asyncio

BUDGET = 4096
ESCAPED_LOG = ('log="q"\\\t\x00\x01\x1b\r\ncafé 界 🔍\n' * 300 + "done\n").encode()


def _page(result: CallToolResult, budget: int = BUDGET) -> dict[str, Any]:
    (block,) = result.content
    assert isinstance(block, TextContent)
    assert not result.is_error, block.text
    page_bytes = len(block.text.encode())
    assert page_bytes <= budget
    # Parse the model-visible text, not an internal value from before result bounding.
    page = json.loads(block.text)
    assert isinstance(page, dict)
    return page


@pytest.mark.parametrize(
    ("blob", "limit"),
    [
        pytest.param(("a🔍界é" * 6 + "\n").encode(), 7, id="raw-limit-splits-utf8"),
        pytest.param(ESCAPED_LOG, None, id="default-limit-json-escaping"),
        pytest.param(ESCAPED_LOG, 33000, id="explicit-limit-json-escaping"),
    ],
)
async def test_read_output_pages_reconstruct_retained_bytes(
    process_agent: ProcessAgent, blob: bytes, limit: int | None
) -> None:
    await _round_trip(process_agent, blob, limit, BUDGET)


@pytest.mark.parametrize("limit", [4095, 4096, 16000])
@pytest.mark.parametrize(
    "unit",
    ["x", "x\n", '"', "\\", "é", "界", "🔍", "\x01", 'OK: "café" 界 🔍\t\\\n'],
    ids=["ascii", "lines", "quotes", "slashes", "accent", "cjk", "emoji", "controls", "mixed"],
)
async def test_output_page_stress(process_agent: ProcessAgent, unit: str, limit: int) -> None:
    block = unit.encode()
    blob = block * (81_938 // len(block))
    await _round_trip(process_agent, blob, limit, 16_000)


async def _round_trip(
    process_agent: ProcessAgent, blob: bytes, limit: int | None, budget: int
) -> None:
    process_id = process_agent.seed(blob, budget=budget)
    args = {} if limit is None else {"limit": limit}
    offset = 0
    recovered = bytearray()
    while offset < len(blob):
        page = _page(await process_agent.call("read_output", offset=offset, **args), budget)
        end = page["next_offset"]
        assert page["process_id"] == process_id
        assert page["retained_output_bytes"] == len(blob)
        assert page["output_truncated"] is False  # Paging is not spool truncation.
        assert page["offset"] == offset < end <= len(blob)
        assert page["at_end"] is (end == len(blob))
        if limit is not None:
            assert end - offset <= limit
        chunk = page["content"].encode()
        assert chunk == blob[offset:end]
        recovered.extend(chunk)
        offset = end
    assert recovered == blob
    assert process_agent.retain_calls == 0


@pytest.mark.parametrize("controls", [400, 1], ids=["observation-budget", "caller-limit"])
async def test_read_output_query_pages_resume_at_matching_lines(
    process_agent: ProcessAgent, controls: int
) -> None:
    lines = [f'MATCH[{i}] "界"\\' + "\x01" * controls + "🔍\n" for i in range(3)]
    args = {"limit": len(lines[0].encode())} if controls == 1 else {}
    separator = 'match[0] "界" is not a case-sensitive match\n'
    blob = (separator + separator.join(lines) + separator).encode()
    process_agent.seed(blob, budget=BUDGET)

    offset = 0
    for i, line in enumerate(lines):
        page = _page(await process_agent.call("read_output", offset=offset, query="MATCH[", **args))
        assert page["content"] == line
        assert page["match_count"] == len(lines) - i
        assert page["offset"] == offset
        assert page["at_end"] is (i == len(lines) - 1)
        end = page["next_offset"]
        if page["at_end"]:
            assert end == len(blob)
        else:
            assert end == blob.index(lines[i + 1].encode())
        offset = end

    no_match = _page(await process_agent.call("read_output", query="MISSING"))
    assert no_match["match_count"] == 0
    assert no_match["content"] == ""
    assert no_match["next_offset"] == len(blob)
    assert no_match["at_end"] is True


async def test_read_output_one_byte_limit_and_eof(process_agent: ProcessAgent) -> None:
    process_agent.seed(b'\\\t"', budget=BUDGET)
    for offset, expected in enumerate(("\\", "\t", '"', "")):
        page = _page(await process_agent.call("read_output", offset=offset, limit=1))
        assert page["offset"] == offset
        assert page["content"] == expected
        assert page["next_offset"] == min(offset + 1, 3)
        assert page["at_end"] is (offset >= 2)


async def test_session_process_read_output_reconstructs_retained_bytes(
    process_agent: ProcessAgent,
) -> None:
    runtime = process_agent.shell_runtime
    assert runtime is not None
    process_agent.budget = BUDGET
    runtime.set_output_byte_limit(BUDGET)
    line = 'line "界"\\\x01 🔍\n'
    sentinel = "session-middle-sentinel\n"
    expected = (line * 300 + sentinel + line * 300).encode()
    payload = f"({line!r} * 300 + {sentinel!r} + {line!r} * 300)"
    code = f"import sys; sys.stdout.buffer.write({payload}.encode())"
    launch = await runtime.call_tool(
        "bash",
        {"command": shlex.join([sys.executable, "-c", code]), "run_in_background": False},
    )
    assert not launch.is_error
    metadata = process_result_metadata(launch)
    assert metadata is not None
    assert metadata["process_status"] == "completed"
    process_id = metadata["process_id"]

    offset = 0
    recovered = bytearray()
    while offset < len(expected):
        page = _page(await process_agent.call("read_output", process_id=process_id, offset=offset))
        end = page["next_offset"]
        assert page["offset"] == offset < end <= len(expected)
        assert page["has_more"] is (end < len(expected))
        recovered.extend(page["content"].encode())
        offset = end
    assert recovered == expected


async def test_subcharacter_limit_reports_how_to_retry_without_losing_data(
    process_agent: ProcessAgent,
) -> None:
    process_agent.seed("🔍END".encode(), budget=BUDGET)
    result = await process_agent.call("read_output", limit=3)
    assert result.is_error
    block = result.content[0]
    assert isinstance(block, TextContent)
    assert "limit" in block.text
    page = _page(await process_agent.call("read_output", limit=4))
    assert page["content"] == "🔍"
    assert page["next_offset"] == 4
    followup = _page(await process_agent.call("read_output", offset=page["next_offset"]))
    assert followup["content"] == "END"
    assert followup["at_end"]


async def test_long_match_identifies_raw_recovery_offset_and_next_match(
    process_agent: ProcessAgent,
) -> None:
    prefix = b"skip this line\n"
    long_line = b"\x01" * 1000 + b"MATCH=hidden\n"
    last = b"MATCH=last\n"
    process_agent.seed(prefix + long_line + last, budget=BUDGET)
    page = _page(await process_agent.call("read_output", query="MATCH="))
    assert page["match_count"] == 2
    assert page["truncated_match_offset"] == len(prefix)
    assert "without query" in page["recovery"]
    assert page["next_offset"] == len(prefix + long_line)
    next_page = _page(
        await process_agent.call("read_output", query="MATCH=", offset=page["next_offset"])
    )
    assert next_page["content"] == last.decode()
    assert "truncated_match_offset" not in next_page
    raw = _page(
        await process_agent.call(
            "read_output", offset=page["truncated_match_offset"] + len(page["content"].encode())
        )
    )
    assert "MATCH=hidden" in raw["content"]


async def test_invalid_utf8_still_advances_in_source_bytes(process_agent: ProcessAgent) -> None:
    process_agent.seed(b"\xffxyz", budget=BUDGET)
    first = _page(await process_agent.call("read_output", limit=2))
    assert first["content"] == "\ufffdx"
    assert first["next_offset"] == 2
    last = _page(await process_agent.call("read_output", offset=first["next_offset"]))
    assert last["content"] == "yz"
    assert last["at_end"]
