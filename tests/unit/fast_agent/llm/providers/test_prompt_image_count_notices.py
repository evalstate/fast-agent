"""Count-only fitting: wire notices and attempt-local trace evidence."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import TYPE_CHECKING, Any

import pytest

from fast_agent import trace
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.llm.provider.request_images import (
    IMAGE_OMITTED_PLACEHOLDER,
    ChatRequestImageFitter,
    ImageBudget,
    ResponsesRequestImageFitter,
    request_bytes,
)
from fast_agent.mcp.prompt import Prompt

if TYPE_CHECKING:
    from pathlib import Path

_INLINE = "data:image/png;base64,cHJpdmF0ZQ=="
_URL = "https://example.test/image?token=SECRET"


def _chat_image(url: str) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": url, "detail": "high"}}


def test_count_window_tracks_occurrences_across_turns_and_clear() -> None:
    fitter = ChatRequestImageFitter()
    budget = ImageBudget(None, None, None, max_images=2)
    label = {"type": "text", "text": "Compare:"}
    inline, url = _chat_image(_INLINE), _chat_image(_URL)
    first = {"role": "user", "content": [label, inline, url]}
    followup = {"role": "user", "content": [inline, url]}
    history = {"messages": [first, followup]}
    snapshot = deepcopy(history)

    at_limit = {"messages": [first]}
    unchanged, report = fitter.fit(at_limit, budget)
    assert unchanged is at_limit
    assert report.max_images == 2 and not report.changed
    fitted, report = fitter.fit(history, budget)
    assert history == snapshot
    assert report.max_images == 2 and report.omitted == 2
    assert report.request_bytes_after == request_bytes(fitted)
    older, newer = fitted["messages"]
    assert newer == followup
    assert older["content"][0] == label
    for ordinal, notice in enumerate(older["content"][1:], start=1):
        assert notice["type"] == "text"
        assert f"Image {ordinal} omitted" in notice["text"]
        assert "Re-attach at most 2 per turn if needed." in notice["text"]
        assert "earlier" not in notice["text"].lower()

    appended = {"role": "user", "content": [inline]}
    updated, report = fitter.fit({"messages": [first, followup, appended]}, budget)
    assert report.omitted == 3
    assert updated["messages"][0] == older
    third, fourth = updated["messages"][1]["content"]
    assert "Image 3 omitted" in third["text"]
    assert fourth == url and updated["messages"][2] == appended
    assert history == snapshot

    fitter.reset_watermark()
    cleared, report = fitter.fit({"messages": [followup]}, budget)
    assert not report.omitted and cleared["messages"] == [followup]


def test_single_image_window_can_omit_unseen_frames_within_one_tool_output() -> None:
    images = [
        {"type": "input_image", "image_url": _URL},
        {"type": "input_image", "image_url": _INLINE},
        {"type": "input_image", "file_id": "last"},
    ]
    item = {"type": "function_call_output", "call_id": "tool-1", "output": images}
    snapshot = deepcopy(item)
    fitted, report = ResponsesRequestImageFitter().fit(
        {"input": [item]}, ImageBudget(None, None, None, max_images=1)
    )
    assert item == snapshot
    assert report.max_images == 1
    assert report.request_bytes_after == request_bytes(fitted)
    assert fitted["input"][0]["call_id"] == "tool-1"
    first, second, last = fitted["input"][0]["output"]
    assert last == images[-1]
    for ordinal, notice in enumerate([first, second], start=1):
        assert notice["type"] == "input_text"
        assert f"Image {ordinal} omitted" in notice["text"]
        assert "image limit: 1" in notice["text"]
        assert "Re-attach at most 1 per turn if needed." in notice["text"]
        assert "size limit" not in notice["text"]


@pytest.mark.asyncio
async def test_count_trace_is_attempt_local_and_excludes_payloads(tmp_path: Path) -> None:
    output = tmp_path / "count.atif.jsonl"
    llm = PassthroughLLM()
    fitter = ChatRequestImageFitter()
    parts = [_chat_image(_INLINE), _chat_image(_URL), _chat_image(_INLINE)]
    payload = {"messages": [{"role": "user", "content": parts}]}
    async with trace.capture_run(output):
        with llm.usage_accumulator.capture_request("test") as usage:
            usage.begin_attempt()
            _, original = fitter.fit(payload, ImageBudget(None, None, None))
            llm._record_image_fit(original, wire_format="chat_completions")
            llm._record_provider_retry(ValueError("private error"))
            _, retry = fitter.fit(payload, ImageBudget(None, None, None, max_images=2))
            llm._record_image_fit(
                retry, wire_format="chat_completions", trigger="http_400_image_count"
            )
            llm._record_inference(usage, Prompt.assistant("done"))

    data = output.read_text()
    assert "SECRET" not in data and "cHJpdmF0ZQ==" not in data and "private error" not in data
    rows = list(map(json.loads, data.splitlines()))
    first, second = [
        row["extension"]["data"]
        for row in rows
        if row["type"] == "extension"
        and row["extension"]["data"]["kind"] == "model.input_transform"
    ]
    before, after = [
        row["step"]["extensions"]["ai.fast-agent"]["input_images"]
        for row in rows
        if row["type"] == "step"
    ]
    assert "max_images" not in first and "max_images" not in before
    assert first["request_id"] == second["request_id"]
    assert first["attempt"] == 1 and second["attempt"] == 2
    assert second["trigger"] == "http_400_image_count"
    assert after["max_images"] == second["max_images"] == 2
    assert after["before"] == second["images_before"] == 3
    assert after["after"] == second["images_after"] == 2
    assert [d["slot"] for d in second["decisions"]] == [0, 1, 2]
    assert second["decisions"][0]["reason"] == "image_count"


def test_mixed_byte_and_count_budget_keeps_legacy_notice_and_report() -> None:
    payload = {"messages": [{"role": "user", "content": [_chat_image(_URL)] * 2}]}
    fitted, report = ChatRequestImageFitter().fit(
        payload, ImageBudget(None, None, 10_000, max_images=1)
    )
    assert report.max_images is None
    assert fitted["messages"][0]["content"][0]["text"] == IMAGE_OMITTED_PLACEHOLDER
