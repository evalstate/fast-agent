from __future__ import annotations

import base64
import hashlib
import io
import random
from dataclasses import replace
from typing import Any

import pytest
from PIL import Image

from fast_agent import trace
from fast_agent.llm.provider.image_observations import (
    align_responses_fit,
    combine_image_fits,
    prepared_image_evidence,
    responses_image_rewrites,
)
from fast_agent.llm.provider.request_images import (
    IMAGE_OMITTED_PLACEHOLDER,
    ImageBudget,
    MessagesRequestImageFitter,
    ResponsesRequestImageFitter,
    image_slots,
    request_bytes,
)

_DISABLED = ImageBudget(None, None, None)


def _png(width: int, height: int) -> bytes:
    stream = io.BytesIO()
    pixels = random.Random(0).randbytes(width * height * 3)
    Image.frombytes("RGB", (width, height), pixels).save(stream, format="PNG")
    return stream.getvalue()


def _inline(raw: bytes, mime: str = "image/png") -> dict[str, Any]:
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": mime,
            "data": base64.b64encode(raw).decode("ascii"),
        },
    }


def _url() -> dict[str, Any]:
    return {"type": "image", "source": {"type": "url", "url": "https://example.test/private.png"}}


def _messages(*parts: dict[str, Any]) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": list(parts)}]}


def _placeholder(**fields: Any) -> dict[str, Any]:
    return {"type": "text", "text": IMAGE_OMITTED_PLACEHOLDER, **fields}


def test_byte_pressure_leaves_short_urls_and_reports_impossible_fit() -> None:
    payload = _messages({"type": "text", "text": "large" * 500}, _url(), _url())
    fitted, report = MessagesRequestImageFitter().fit(
        payload, replace(_DISABLED, max_request_bytes=request_bytes(payload) - 1)
    )

    assert fitted is payload
    assert report.over_budget is True
    assert report.request_bytes_after == request_bytes(payload)
    assert report.omitted == 0
    assert report.decisions == [
        {"slot": 0, "source_kind": "url", "action": "unchanged"},
        {"slot": 1, "source_kind": "url", "action": "unchanged"},
    ]


@pytest.mark.parametrize("limit_offset", [0, -1])
def test_byte_budget_prices_each_placeholder_including_cache_control(limit_offset: int) -> None:
    anchor = {"type": "ephemeral", "scope": "é" * 300}
    first = {**_inline(_png(32, 32)), "cache_control": anchor}
    second = _inline(_png(16, 16))
    expected_after_one = _messages(_placeholder(cache_control=anchor), second)
    budget = replace(_DISABLED, max_request_bytes=request_bytes(expected_after_one) + limit_offset)

    fitted, report = MessagesRequestImageFitter().fit(_messages(first, second), budget)

    expected = (
        expected_after_one
        if limit_offset == 0
        else _messages(_placeholder(cache_control=anchor), _placeholder())
    )
    assert fitted == expected
    assert report.request_bytes_after == request_bytes(expected)
    assert report.over_budget is False


def test_hard_cap_impossible_even_without_images_does_not_drop_the_newest_image() -> None:
    text = {"type": "text", "text": "X" * 8000}
    image = _inline(_png(32, 32))
    fitted, report = MessagesRequestImageFitter().fit(
        _messages(text, image, image), replace(_DISABLED, max_request_bytes=100)
    )

    assert fitted == _messages(text, _placeholder(), image)
    assert report.over_budget is True


def test_short_url_can_be_omitted_if_it_frees_a_useful_upload_slot() -> None:
    image = _inline(_png(32, 32))
    expected = _messages(_placeholder(), image)
    projected = request_bytes(expected) - request_bytes(image) + 512
    payload = _messages(_url(), image)

    fitted, report = MessagesRequestImageFitter().fit(
        payload, replace(_DISABLED, max_request_bytes=projected, url_image_slots=1)
    )

    assert fitted == expected
    assert report.request_bytes_after == request_bytes(expected) > request_bytes(payload)
    assert report.over_budget is False
    assert report.decisions[0]["reason"] == "request_bytes"


@pytest.mark.parametrize("messages_wire", [True, False])
def test_file_id_images_count_toward_total_cap_but_not_url_cap(messages_wire: bool) -> None:
    if messages_wire:
        fitter = MessagesRequestImageFitter()
        file = {"type": "image", "source": {"type": "file", "file_id": "private-file"}}
        url = _url()
        payload = _messages(file, url, file)
    else:
        fitter = ResponsesRequestImageFitter()
        file = {"type": "input_image", "file_id": "private-file"}
        url = {"type": "input_image", "image_url": "https://example.test/private.png"}
        payload = {
            "input": [{"type": "function_call_output", "call_id": "1", "output": [file, url, file]}]
        }

    _, report = fitter.fit(payload, replace(_DISABLED, max_images=2, max_url_images=0))

    assert report.images == 3
    assert report.omitted == 2
    assert report.over_budget is None
    assert report.decisions == [
        {"slot": 0, "source_kind": "file", "action": "omitted", "reason": "image_count"},
        {"slot": 1, "source_kind": "url", "action": "omitted", "reason": "url_count"},
        {"slot": 2, "source_kind": "file", "action": "unchanged"},
    ]


def test_final_decisions_trace_source_and_output_bytes_on_a_warm_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    large = _png(46, 45)
    small = _png(6, 7)
    payload = _messages(
        _inline(large),
        {
            "type": "tool_result",
            "tool_use_id": "call",
            "content": [_inline(large), _url(), _inline(small)],
        },
    )
    enabled = False
    monkeypatch.setattr(trace, "enabled", lambda: enabled)
    fitter = MessagesRequestImageFitter()
    normalizing = replace(_DISABLED, max_dimension=16)
    normalized, _ = fitter.fit(payload, normalizing)
    original_block, tool = normalized["messages"][0]["content"]
    limit = request_bytes(_messages(_placeholder(), tool))

    budget = replace(normalizing, max_request_bytes=limit)
    fitted, untraced = fitter.fit(payload, budget)
    enabled = True
    refitted, report = fitter.fit(payload, budget)
    output = fitted["messages"][0]["content"][1]["content"][0]["source"]
    output_bytes = base64.b64decode(output["data"])
    assert request_bytes(original_block) > request_bytes(_placeholder())
    assert refitted == fitted
    assert report.images == 4
    assert (report.omitted, report.resized, report.reencoded) == (1, 1, 0)
    assert [decision["action"] for decision in report.decisions] == [
        "omitted",
        "resized",
        "unchanged",
        "unchanged",
    ]
    assert [decision["slot"] for decision in report.decisions] == [0, 1, 2, 3]
    assert report.decisions[0] == {
        "placeholder": [0, "content", 0],
        "slot": 0,
        "source_kind": "inline",
        "action": "omitted",
        "reason": "request_bytes",
        "mime_type": "image/png",
        "size_bytes": len(large),
        "width": 46,
        "height": 45,
        "sha256": hashlib.sha256(large).hexdigest(),
    }
    assert report.decisions[1]["sha256"] == report.decisions[0]["sha256"]
    assert report.decisions[1]["output_sha256"] == hashlib.sha256(output_bytes).hexdigest()
    assert report.decisions[1]["output_mime_type"] == output["media_type"]
    assert report.decisions[1]["output_size_bytes"] == len(output_bytes)
    assert report.decisions[1]["output_width"] == 16
    assert report.decisions[3]["sha256"] == hashlib.sha256(small).hexdigest()
    assert [decision["action"] for decision in untraced.decisions] == [
        decision["action"] for decision in report.decisions
    ]
    assert all(
        "sha256" not in decision and "wire_slot" not in decision for decision in untraced.decisions
    )
    assert report.decisions[1]["wire_slot"] == 0
    assert report.decisions[1]["wire_position"] == [0, "content", 1, "content", 0]
    assert "private.png" not in repr(report.decisions)


def test_trace_fingerprints_unchanged_inline_when_normalization_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(trace, "enabled", lambda: True)
    raw = _png(3, 2)
    payload = _messages(_inline(raw))
    fitted, report = MessagesRequestImageFitter().fit(payload, _DISABLED)

    assert fitted is payload
    [decision] = report.decisions
    assert (decision["slot"], decision["wire_slot"], decision["action"]) == (0, 0, "unchanged")
    assert decision["sha256"] == decision["output_sha256"] == hashlib.sha256(raw).hexdigest()
    assert (decision["size_bytes"], decision["width"], decision["height"]) == (len(raw), 3, 2)


def test_animation_is_not_flattened_to_satisfy_per_image_limits() -> None:
    stream = io.BytesIO()
    first = Image.new("RGB", (32, 32), "red")
    first.save(stream, format="GIF", save_all=True, append_images=[Image.new("RGB", first.size)])
    payload = _messages(_inline(stream.getvalue(), "image/gif"))

    fitted, report = MessagesRequestImageFitter().fit(
        payload, replace(_DISABLED, max_dimension=8, max_image_bytes=32)
    )

    assert fitted is payload
    assert report.decisions[0]["reason"] == "animated"
    assert report.decisions[0]["action"] == "unchanged"


@pytest.mark.parametrize("empty", [{}, {"messages": []}, _messages({"type": "text", "text": ""})])
def test_image_free_request_clears_eviction_without_serializing_request(
    empty: dict[str, Any],
) -> None:
    fitter = MessagesRequestImageFitter()
    image = _inline(_png(16, 16))
    payload = _messages(image, image)
    budget = replace(_DISABLED, max_images=1, low_water_request_bytes=100)
    assert fitter.fit(payload, budget)[1].omitted == 1

    _, empty_report = fitter.fit(
        {**empty, "sdk_sentinel": object()}, replace(_DISABLED, max_request_bytes=1)
    )
    fitted, report = fitter.fit(payload, _DISABLED)

    assert empty_report.decisions == []
    assert empty_report.over_budget is None
    assert fitted is payload
    assert report.omitted == 0


def test_retry_tracks_sparse_survivors_but_only_persists_leading_omissions() -> None:
    fitter = MessagesRequestImageFitter()
    image = _inline(_png(32, 32))
    payload = _messages(image, _url(), image, image)
    fitter.fit(payload, _DISABLED)
    retry_expected = _messages(_placeholder(), _url(), _placeholder(), image)
    retry, report = fitter.fit(
        payload,
        replace(_DISABLED, max_request_bytes=request_bytes(retry_expected)),
        update_watermark=False,
    )
    assert retry == retry_expected
    fitter.record_retry(report)

    fallback, fallback_report = fitter.fit(
        retry, replace(_DISABLED, max_url_images=0), update_watermark=False
    )
    assert fallback == _messages(_placeholder(), _placeholder(), _placeholder(), image)
    fitter.record_retry(fallback_report)

    next_turn, report = fitter.fit(payload, _DISABLED)
    assert next_turn == _messages(_placeholder(), _placeholder(), image, image)
    assert [d["slot"] for d in report.decisions if d["action"] == "omitted"] == [0, 1]


@pytest.mark.parametrize("change", ["removed", "introduced", "reordered"])
def test_ambiguous_rewrite_reports_independent_wire_slots(
    monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    monkeypatch.setattr(trace, "enabled", lambda: True)
    first, second = _png(8, 8), _png(16, 16)
    before = [
        {
            "type": "input_image",
            "image_url": f"data:image/png;base64,{base64.b64encode(raw).decode()}",
        }
        for raw in (first, second)
    ]
    after = before[:1] if change == "removed" else list(reversed(before))
    if change == "introduced":
        before = []
    original = [{"role": "user", "content": before}]
    wire = [{"role": "user", "content": after}]

    report = responses_image_rewrites(original, wire)
    assert report is not None
    evidence = prepared_image_evidence(report)
    assert evidence["coverage"] == "partial"
    assert evidence["decisions"] == []
    rows: Any = evidence["uncorrelated"]
    assert [row["slot"] for row in rows["input"]] == list(range(len(before)))
    assert [row["wire_slot"] for row in rows["wire"]] == list(range(len(after)))
    wire_digests = (
        [hashlib.sha256(first).hexdigest()]
        if change == "removed"
        else [hashlib.sha256(second).hexdigest(), hashlib.sha256(first).hexdigest()]
    )
    assert [row["sha256"] for row in rows["wire"]] == wire_digests
    assert all("slot" not in row for row in rows["wire"])
    assert all("wire_slot" not in row for row in rows["input"])


def test_retry_with_different_cardinality_keeps_a_partial_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(trace, "enabled", lambda: True)
    fitter = MessagesRequestImageFitter()
    a, b = _inline(_png(8, 8)), _inline(_png(16, 16))
    _, first = fitter.fit(_messages(a, b), _DISABLED)
    _, later = fitter.fit(_messages(b), _DISABLED)
    report = combine_image_fits(first, later)
    evidence = prepared_image_evidence(report)

    assert (report.images, report.images_after, report.omitted) == (2, 1, 0)
    assert evidence["coverage"] == "partial"
    assert evidence["decisions"] == []
    rows: Any = evidence["uncorrelated"]
    assert len(rows["input"]) == 2
    assert [row["sha256"] for row in rows["wire"]] == [
        hashlib.sha256(base64.b64decode(b["source"]["data"])).hexdigest()
    ]


def test_suffix_rebases_only_transmitted_placeholders(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(trace, "enabled", lambda: True)
    image = {"type": "input_image", "image_url": "https://private.invalid/image"}
    inputs = [{"role": "user", "content": [dict(image)]} for _ in range(3)]
    fitted, report = ResponsesRequestImageFitter().fit(
        {"input": inputs}, replace(_DISABLED, max_images=1)
    )
    _, *suffix = fitted["input"]
    assert [item["content"][0]["type"] for item in suffix] == ["input_text", "input_image"]
    evidence = prepared_image_evidence(
        report, transmitted=image_slots(suffix, "responses"), skipped_items=1
    )
    assert evidence["coverage"] == "complete"
    decisions: Any = evidence["decisions"]
    prior, omitted, kept = decisions
    assert prior["prepared_placeholder"] == [0, "content", 0]
    assert "placeholder" not in prior and "wire_slot" not in prior
    assert omitted["placeholder"] == [0, "content", 0] and "wire_slot" not in omitted
    assert kept["slot"] == 2 and kept["wire_slot"] == 0
    assert kept["wire_position"] == [1, "content", 0]


def test_responses_prefix_shifts_only_proven_fit_positions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(trace, "enabled", lambda: True)
    image = {"type": "input_image", "image_url": "https://private.invalid/image"}
    inputs = [{"role": "user", "content": [dict(image)]} for _ in range(2)]
    fitted, report = ResponsesRequestImageFitter().fit(
        {"input": inputs}, replace(_DISABLED, max_images=1)
    )
    items = fitted["input"]
    prefix = {"role": "developer", "type": "additional_tools", "tools": []}
    prepared = [prefix, *items]
    aligned = align_responses_fit(report, items, prepared)
    assert aligned.decisions[0]["placeholder"] == [1, "content", 0]
    assert aligned.decisions[1]["wire_position"] == [2, "content", 0]
    assert report.decisions[0]["placeholder"] == [0, "content", 0]

    # A metadata override or an extra image is not a proven prefix.
    for replacement in ([prefix, *reversed(items)], [inputs[0], *items]):
        uncertain = align_responses_fit(report, items, replacement)
        evidence = prepared_image_evidence(uncertain)
        assert evidence["coverage"] == "partial"
        assert evidence["decisions"] == [] and evidence["uncorrelated"]
