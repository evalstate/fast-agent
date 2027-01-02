"""Offline Responses custom-input stream boundaries."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest
from mcp_types import Tool

from fast_agent.config import OpenAISettings, ProgrammaticToolCallingSettings, Settings
from fast_agent.context import Context
from fast_agent.llm.provider.openai.responses import ResponsesLLM
from fast_agent.llm.provider.streaming_timeouts import ToolInputRunawayError
from fast_agent.ptc import PTC_TOOL_NAME, ProgrammaticToolRuntime
from fast_agent.ptc.literals import decode_literals

if TYPE_CHECKING:
    from collections.abc import AsyncIterator


@pytest.fixture
def llm(monkeypatch: pytest.MonkeyPatch) -> ResponsesLLM:
    llm = ResponsesLLM(
        context=Context(config=Settings(responses=OpenAISettings(api_key="test"))),
        model="gpt-test",
    )
    monkeypatch.setattr(llm, "_tool_input_stream_delta_limit", lambda model: 3)
    return llm


def _item(index: int, raw: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        type="response.output_item.added" if raw is None else "response.output_item.done",
        output_index=index,
        item=SimpleNamespace(
            type="custom_tool_call",
            id=f"ctc_{index}",
            call_id=f"call_{index}",
            name=PTC_TOOL_NAME,
            input=raw or "",
        ),
    )


def _delta(index: int | None, text: str, item_id: str | None = None) -> SimpleNamespace:
    event = SimpleNamespace(
        type="response.custom_tool_call_input.delta", output_index=index, delta=text
    )
    if item_id is not None:
        event.item_id = item_id
    return event


async def _stream(*events: SimpleNamespace) -> AsyncIterator[SimpleNamespace]:
    for event in events:
        yield event


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("indexes", "ids"),
    [
        pytest.param((0, 0, 0, 0), ("ctc_0", "rotated", "again", "last"), id="rotating-id"),
        pytest.param((0, 0, 0, 0), ("ctc_0", None, "ctc_0", None), id="missing-id"),
        pytest.param((0, None, 0, None), ("ctc_0",) * 4, id="missing-index"),
    ],
)
async def test_one_input_budget_per_output_index(
    llm: ResponsesLLM, indexes: tuple[int | None, ...], ids: tuple[str | None, ...]
) -> None:
    stream = _stream(
        _item(0),
        *(
            _delta(i, text, item_id)
            for i, text, item_id in zip(indexes, ("λ", "  ", "abc", "\n"), ids, strict=True)
        ),
        SimpleNamespace(type="response.incomplete", response=SimpleNamespace(status="incomplete")),
    )
    with pytest.raises(ToolInputRunawayError) as caught:
        await llm._process_stream(stream, "gpt-test", None)
    assert caught.value.tool_name == PTC_TOOL_NAME
    assert caught.value.deltas == 4
    assert caught.value.chars == 7
    assert caught.value.whitespace_only_deltas == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("indexed", [True, False])
async def test_interleaved_inputs_keep_separate_budgets_and_raw_text(
    llm: ResponsesLLM, indexed: bool
) -> None:
    chunks: dict[str, list[str]] = {"call_0": [], "call_1": []}

    def record(event: str, payload: dict[str, Any] | None) -> None:
        if event == "delta" and payload:
            chunks[payload["tool_use_id"]].append(payload["chunk"])

    llm.add_tool_stream_listener(record)
    a, b = (0, 1) if indexed else (None, None)
    first = ("pass\r\n# %% lit", "eral:src\r\n\\", "# %% literal:data\r\nλ  ")
    second = ("pass\n# %% literal:", "src\ne", "\u0301")
    stream = _stream(
        _item(0),
        _item(1),
        _delta(a, first[0], "ctc_0"),
        _delta(b, second[0], "ctc_1"),
        _delta(a, first[1], "rotated" if indexed else "ctc_0"),
        _delta(b, second[1], None if indexed else "ctc_1"),
        _delta(a, first[2], "ctc_0"),
        _delta(b, second[2], "ctc_1"),
        _item(1, "".join(second)),
        _item(0, "".join(first)),
        SimpleNamespace(
            type="response.completed", response=SimpleNamespace(status="completed", output=[])
        ),
    )
    response, _ = await llm._process_stream(stream, "gpt-test", None)
    assert chunks == {"call_0": list(first), "call_1": list(second)}
    calls = llm._extract_tool_calls(response, literal_tool="exact")
    assert calls
    assert decode_literals(calls["call_0"].params.arguments or {}) == (
        "pass\r\n",
        {"src": "# %% literal:data\r\nλ  "},
    )
    assert decode_literals(calls["call_1"].params.arguments or {}) == ("pass\n", {"src": "e\u0301"})


@pytest.mark.asyncio
async def test_incomplete_stream_never_exposes_a_runnable_prefix(llm: ResponsesLLM) -> None:
    # Even the partial input is valid Python with a valid literal block.
    raw = "await sink()\n# %% literal:src\npartial"
    partial = _item(0, raw).item
    stream = _stream(
        _item(0),
        _delta(0, raw),
        SimpleNamespace(
            type="response.incomplete",
            response=SimpleNamespace(status="incomplete", output=[partial]),
        ),
    )
    response, summary = await llm._process_stream(stream, "gpt-test", None)
    runtime = ProgrammaticToolRuntime(
        ProgrammaticToolCallingSettings(enabled=True, literal_blocks="on")
    )
    try:
        runtime.model_tools(
            [Tool(name="sink", input_schema={"type": "object"})], tool_format="freeform"
        )
        ctx = llm._responses_completion_context(llm.default_request_params, [runtime.tool()])
        calls = llm._finalize_response(response, summary, ctx).tool_calls
        assert calls
        arguments = calls["call_0"].params.arguments
        assert arguments == {}
        dispatch = AsyncMock()
        result = await runtime.execute(arguments, dispatch)
        assert result.is_error
        dispatch.assert_not_called()
    finally:
        await runtime.close()
