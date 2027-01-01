"""OpenResponses image counts at the serialized SDK boundary, with no live server."""

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal
from unittest.mock import Mock

import httpx2
import pytest
from openai import APIStatusError, AsyncOpenAI, BadRequestError

import fast_agent.trace as trace
from fast_agent.config import OpenResponsesSettings, Settings
from fast_agent.context import Context
from fast_agent.core.exceptions import ModelConfigError
from fast_agent.llm.provider.openai.openresponses import OpenResponsesLLM
from fast_agent.llm.provider.openai.responses import ResponsesLLM
from fast_agent.llm.request_params import RequestParams

pytestmark = pytest.mark.asyncio

_LIMIT = "At most 2 image(s) may be provided in one prompt. (parameter=image)"
_OLD = "https://example.invalid/old.png"
_NEW = "data:image/png;base64,bmV3"


def _items() -> list[dict[str, Any]]:
    return [
        {
            "type": "message",
            "role": "user",
            "content": [
                {"type": "input_text", "text": "compare"},
                {"type": "input_image", "image_url": _OLD},
            ],
        },
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": [
                {"type": "input_image", "image_url": _OLD},
                {"type": "input_text", "text": "frames"},
                {"type": "input_image", "image_url": _NEW},
            ],
        },
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_image", "image_url": _NEW}],
        },
    ]


def _images(items: list[dict[str, Any]]) -> list[str]:
    return [
        part["image_url"]
        for item in items
        for part in item.get("content", item.get("output", []))
        if part["type"] == "input_image"
    ]


def _success() -> httpx2.Response:
    event = {
        "type": "response.completed",
        "sequence_number": 1,
        "response": {
            "id": "resp_1",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "id": "msg_1",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "ok", "annotations": []}],
                }
            ],
        },
    }
    return httpx2.Response(
        200, headers={"content-type": "text/event-stream"}, text=f"data: {json.dumps(event)}\n\n"
    )


def _error(message: str = _LIMIT, status: int = 400) -> httpx2.Response:
    return httpx2.Response(status, json={"error": {"message": message}})


def _setup(
    monkeypatch: pytest.MonkeyPatch,
    *responses: httpx2.Response,
    limit: int | Literal["auto"] | None = "auto",
    provider: type[ResponsesLLM] = OpenResponsesLLM,
) -> tuple[ResponsesLLM, list[dict[str, Any]]]:
    config = Settings(openresponses=OpenResponsesSettings(max_prompt_images=limit))
    llm = provider(context=Context(config=config), model="local-model", transport="sse")
    bodies: list[dict[str, Any]] = []

    async def respond(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/v1/responses"
        bodies.append(json.loads(await request.aread()))
        return responses[len(bodies) - 1]

    def client() -> AsyncOpenAI:
        return AsyncOpenAI(
            api_key="offline",
            base_url="https://example.invalid/v1",
            max_retries=0,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
        )

    monkeypatch.setattr(llm, "_responses_client", client)
    return llm, bodies


async def test_adapts_once_and_remembers_only_the_wire_model(monkeypatch: pytest.MonkeyPatch):
    llm, bodies = _setup(monkeypatch, _error(), _success(), _success(), _success())
    original = _items()
    params = RequestParams(metadata={"extra_body": {"model": "wire-model", "top_k": 7}})
    await llm._responses_completion(original, params)
    await llm._responses_completion(original, params)
    await llm._responses_completion(original, RequestParams())

    assert original == _items() == llm.history.get()
    assert bodies[0]["input"] == bodies[3]["input"] == original
    assert bodies[0]["model"] == bodies[1]["model"] == "wire-model"
    assert bodies[1] == bodies[2]
    assert bodies[1]["top_k"] == 7
    assert "max_prompt_images" not in bodies[1]
    fitted = bodies[1]["input"]
    assert _images(fitted) == [_NEW, _NEW]
    assert fitted[0]["content"][0] == original[0]["content"][0]
    assert fitted[1]["call_id"] == "call_1"
    assert fitted[1]["output"][0]["type"] == "input_text"
    assert fitted[1]["output"][1:] == original[1]["output"][1:]


async def test_retry_and_learned_cap_preserve_local_image_provenance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    path = tmp_path / "frame.png"
    path.write_bytes(b"new")
    items = _items()
    items[1]["output"][-1]["image_url"] = path.as_uri()
    items[2]["content"][0]["image_url"] = path.as_uri()
    original = deepcopy(items)
    llm, bodies = _setup(
        monkeypatch, _error(), _success(), _error(_LIMIT.replace("2", "1")), _success(), _success()
    )
    warning = Mock()
    monkeypatch.setattr(llm.logger, "warning", warning)
    output = tmp_path / "openresponses.atif.jsonl"
    async with trace.capture_run(output):
        for _ in range(3):
            with llm.usage_accumulator.capture_request("local-model") as usage:
                usage.begin_attempt()
                reply = await llm._responses_completion(items, RequestParams())
                llm._record_inference(usage, reply)
    assert warning.call_count == 2
    assert [call.args[0] for call in warning.call_args_list] == [
        "OpenResponses rejected 4 images; retrying with a limit of 2.",
        "OpenResponses rejected 2 images; retrying with a limit of 1.",
    ]
    assert items == original
    assert _images(bodies[0]["input"]) == [_OLD, _OLD, _NEW, _NEW]
    assert _images(bodies[1]["input"]) == [_NEW, _NEW]
    assert bodies[1] == bodies[2]
    assert _images(bodies[3]["input"]) == [_NEW]
    assert bodies[3] == bodies[4]
    assert "image limit: 1" in bodies[3]["input"][0]["content"][1]["text"]
    assert "Image 3 omitted" in bodies[3]["input"][1]["output"][2]["text"]
    assert llm.history.get() == bodies[0]["input"]

    rows = [json.loads(line) for line in output.read_text().splitlines()]
    notes = [
        row["extension"]["data"]
        for row in rows
        if row["type"] == "extension"
        and row["extension"]["data"]["kind"] == "model.input_transform"
    ]
    assert [(n["trigger"], n["attempt"]) for n in notes] == [
        ("provider", 1),
        ("http_400_image_count", 2),
        ("budget", 1),
        ("http_400_image_count", 2),
        ("budget", 1),
    ]
    assert notes[0]["request_id"] == notes[1]["request_id"] != notes[2]["request_id"]
    for note, cap in zip(notes[1:], (2, 2, 1, 1), strict=True):
        assert (note["images_before"], note["images_after"], note["max_images"]) == (4, cap, cap)
        assert note["fit_bytes_before"] > 0 and note["fit_bytes_after"] > 0
        for decision in note["decisions"][-cap:]:
            assert decision["source_kind"] == "url"
            assert decision["delivery"] == "inline"
    assert path.as_uri() not in json.dumps(notes)


@pytest.mark.parametrize(
    ("limit", "status", "message", "sent"),
    [
        (None, 400, _LIMIT, 4),
        (3, 400, _LIMIT, 3),
        ("auto", 400, "Context window exceeded", 4),
        ("auto", 413, _LIMIT, 4),
    ],
)
async def test_nonadaptive_requests(monkeypatch, limit, status, message, sent):
    llm, bodies = _setup(monkeypatch, _error(message, status), _success(), limit=limit)
    with pytest.raises(APIStatusError) as exc:
        await llm._responses_completion(_items(), RequestParams())
    assert exc.value.status_code == status
    await llm._responses_completion(_items(), RequestParams())
    assert [len(_images(body["input"])) for body in bodies] == [sent, sent]


async def test_failed_retry_does_not_learn_or_loop(monkeypatch: pytest.MonkeyPatch):
    llm, bodies = _setup(monkeypatch, _error(), _error(_LIMIT.replace("2", "1")), _success())
    with pytest.raises(BadRequestError, match="At most 1"):
        await llm._responses_completion(_items(), RequestParams())
    await llm._responses_completion(_items(), RequestParams())
    assert [len(_images(body["input"])) for body in bodies] == [4, 2, 4]


@pytest.mark.parametrize("limit", [2, "auto"])
async def test_metadata_input_is_fitted_instead_of_history(monkeypatch, limit):
    responses = [_error()] if limit == "auto" else []
    llm, bodies = _setup(monkeypatch, *responses, _success(), _success(), _success(), limit=limit)
    history = [_items()[0]]
    override = _items()
    params = RequestParams(metadata={"input": override})
    await llm._responses_completion(history, params)
    await llm._responses_completion(history, params)
    await llm._responses_completion(history, RequestParams(metadata={"input": "text only"}))
    if limit == "auto":
        assert bodies[0]["input"] == override
    assert _images(bodies[-3]["input"]) == [_NEW, _NEW]
    assert bodies[-3] == bodies[-2]
    assert bodies[-1]["input"] == "text only"
    assert override == _items()
    assert llm.history.get() == history


@pytest.mark.parametrize("override", ["extra_body", "tuple", "content", "output", "model"])
async def test_unsupported_overrides_only_conflict_with_fixed_cap(monkeypatch, tmp_path, override):
    items = _items()
    if override in ("content", "output"):
        item = items[0 if override == "content" else 1]
        item[override] = tuple(item[override])
    metadata = {"input": tuple(items) if override == "tuple" else items}
    if override == "extra_body":
        metadata = {"extra_body": metadata}
    elif override == "model":
        metadata = {"extra_body": {"model": None}}
    params = RequestParams(metadata=metadata)

    llm, bodies = _setup(monkeypatch, limit=2)
    with pytest.raises(ModelConfigError, match="max_prompt_images"):
        await llm._responses_completion(_items(), params)
    assert not bodies

    llm, bodies = _setup(monkeypatch, _success(), limit=None)
    await llm._responses_completion(_items(), params)
    assert bodies[0]["input"] == _items()

    llm, bodies = _setup(
        monkeypatch, _error(), _error(), _success(), _success(), _error(_LIMIT.replace("2", "1"))
    )
    with pytest.raises(BadRequestError):
        await llm._responses_completion(_items(), params)
    await llm._responses_completion(_items(), RequestParams())
    async with trace.capture_run(tmp_path / "override.atif.jsonl"):
        with llm.usage_accumulator.capture_request("local-model") as usage:
            usage.begin_attempt()
            reply = await llm._responses_completion(_items(), params)
            assert usage.image_fit is None
            llm._record_inference(usage, reply)
    with pytest.raises(BadRequestError):
        await llm._responses_completion(_items(), params)
    assert [len(_images(b["input"])) for b in bodies] == [4, 4, 2, 4, 4]


async def test_learned_cap_does_not_break_extra_body_text_override(monkeypatch):
    llm, bodies = _setup(monkeypatch, _error(), _success(), _success())
    await llm._responses_completion(_items(), RequestParams())
    params = RequestParams(metadata={"extra_body": {"input": "text only"}})
    await llm._responses_completion(_items(), params)
    assert bodies[-1]["input"] == "text only"


@pytest.mark.parametrize("retry", [False, True])
async def test_stream_failure_neither_replays_output_nor_learns(monkeypatch, retry):
    responses = [_error()] if retry else []
    llm, bodies = _setup(monkeypatch, *responses, _success(), _success())

    async def fail_after_event(stream, model, capture_filename):
        async for _ in stream:
            response = _error()
            response.request = httpx2.Request("POST", "https://example.invalid/v1/responses")
            raise BadRequestError(_LIMIT, response=response, body={"message": _LIMIT})

    with monkeypatch.context() as patch:
        patch.setattr(llm, "_process_stream", fail_after_event)
        with pytest.raises(BadRequestError):
            await llm._responses_completion(_items(), RequestParams())
    await llm._responses_completion(_items(), RequestParams())
    assert [len(_images(body["input"])) for body in bodies] == ([4, 2, 4] if retry else [4, 4])


async def test_responses_provider_is_not_subject_to_openresponses_cap(monkeypatch):
    llm, bodies = _setup(monkeypatch, _error(), provider=ResponsesLLM, limit=2)
    with pytest.raises(BadRequestError):
        await llm._responses_completion(_items(), RequestParams())
    assert [body["input"] for body in bodies] == [_items()]
