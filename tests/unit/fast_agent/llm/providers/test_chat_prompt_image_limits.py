"""Count Chat images at the SDK boundary, including retries and attempt traces."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import TYPE_CHECKING, Any

import httpx2
import pytest
from mcp_types import CallToolResult, ImageContent, ResourceLink, TextContent
from openai import APIStatusError, AsyncOpenAI, BadRequestError

from fast_agent import trace
from fast_agent.config import GenericSettings, HuggingFaceSettings, Settings
from fast_agent.context import Context
from fast_agent.core.exceptions import ModelConfigError
from fast_agent.llm.provider.openai.llm_generic import DEFAULT_OLLAMA_BASE_URL, GenericLLM
from fast_agent.llm.provider.openai.llm_huggingface import HUGGINGFACE_BASE_URL, HuggingFaceLLM
from fast_agent.llm.provider.openai.llm_openai import OpenAILLM
from fast_agent.session.trace_export_common import message_usage_report
from fast_agent.types import PromptMessageExtended, RequestParams

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.config.providers import MaxPromptImages

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

_ENDPOINT = "https://dedicated.invalid/v1"
_MODEL = "meta-models/Muse-Glimmer-1.5-30B"
_REMOTE = "https://private.invalid/image.png"
_INLINE = "data:image/png;base64,aW1hZ2U="
_COUNT = "At most 2 image(s) may be provided in one prompt. (parameter=image)"


def _llm(
    cls: type[OpenAILLM], limit: MaxPromptImages = "auto", endpoint: str = _ENDPOINT
) -> OpenAILLM:
    config = Settings(
        hf=HuggingFaceSettings(base_url=endpoint, max_prompt_images=limit),
        generic=GenericSettings(base_url=endpoint, max_prompt_images=limit),
    )
    llm = cls(context=Context(config=config), model=_MODEL, context_window=8192)
    llm.retry_count = 0
    return llm


def _history() -> list[PromptMessageExtended]:
    image = ImageContent(type="image", data="aW1hZ2U=", mime_type="image/png")
    link = ResourceLink(type="resource_link", uri=_REMOTE, name="image", mime_type="image/png")
    return [
        PromptMessageExtended(role="user", content=[TextContent(text="compare"), image, link]),
        PromptMessageExtended(
            role="user",
            tool_results={"call-1": CallToolResult(content=[TextContent(text="result"), image])},
        ),
        PromptMessageExtended(role="user", content=[link, image]),
    ]


def _urls(body: dict[str, Any]) -> list[str]:
    return [
        part["image_url"]["url"]
        for message in body["messages"]
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part["type"] == "image_url"
    ]


def _mock(monkeypatch: pytest.MonkeyPatch, llm: OpenAILLM, *responses: str) -> list[dict[str, Any]]:
    sent: list[dict[str, Any]] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        assert request.method == "POST" and request.url.path.endswith("/chat/completions")
        body = json.loads(request.content)
        sent.append(body)
        result = responses[len(sent) - 1]
        if result not in {"ok", "empty"}:
            status = {"too large": 413, "temporary failure": 500}.get(result, 400)
            return httpx2.Response(status, json={"error": {"message": result}})
        common = {"id": "reply", "created": 0, "model": body["model"]}
        choice = {"index": 0, "finish_reason": "stop"}
        message = {"role": "assistant", "content": "OK"}
        usage = {"prompt_tokens": 11, "completion_tokens": 2, "total_tokens": 13}
        if not body["stream"]:
            return httpx2.Response(
                200,
                json={
                    **common,
                    "object": "chat.completion",
                    "choices": [{**choice, "message": message}],
                    "usage": usage,
                },
            )
        chunk = {**common, "object": "chat.completion.chunk"}
        chunks = [
            {**chunk, "choices": [{**choice, "delta": message}]},
            {**chunk, "choices": [], "usage": usage},
        ]
        sse = "" if result == "empty" else "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, text=sse + "data: [DONE]\n\n"
        )

    monkeypatch.setattr(
        llm,
        "_openai_client",
        lambda: AsyncOpenAI(
            api_key="offline",
            base_url=llm._base_url() or _ENDPOINT,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
            max_retries=0,
        ),
    )
    return sent


async def _run(llm: OpenAILLM, **metadata: Any) -> None:
    request = llm._openai_completion_request(
        llm._convert_extended_messages_to_provider(_history()),
        RequestParams(metadata=metadata),
        None,
    )
    original = deepcopy(request.arguments)
    try:
        await llm._run_openai_completion_request(request)
    finally:
        assert request.arguments == original


@pytest.mark.parametrize("cls", [GenericLLM, HuggingFaceLLM])
async def test_auto_learns_only_for_wire_model_and_preserves_history(
    monkeypatch: pytest.MonkeyPatch, cls: type[OpenAILLM]
) -> None:
    llm = _llm(cls)
    sent = _mock(monkeypatch, llm, _COUNT, "ok", "ok", "ok")
    warnings: list[str] = []
    monkeypatch.setattr(llm.logger, "warning", warnings.append)
    extra = {"model": "on-wire", "temperature": 0.3}
    await _run(llm, extra_body=extra, top_k=7)
    await _run(llm, extra_body=extra, top_k=7)
    await _run(llm)
    [warning] = warnings
    assert "5" in warning and "2" in warning
    assert _ENDPOINT not in warning and _REMOTE not in warning and _COUNT not in warning
    first, retry, learned, other = sent
    assert _urls(first) == _urls(other) == [_INLINE, _REMOTE, _INLINE, _REMOTE, _INLINE]
    assert _urls(retry) == [_REMOTE, _INLINE]
    assert retry == learned
    assert retry["top_k"] == 7 and retry["temperature"] == 0.3 and retry["model"] == "on-wire"
    assert "max_prompt_images" not in retry
    assert any(m.get("tool_call_id") == "call-1" for m in retry["messages"])
    assert "result" in json.dumps(retry["messages"])
    assert "compare" in json.dumps(retry["messages"])


@pytest.mark.parametrize("cls", [GenericLLM, HuggingFaceLLM])
async def test_lower_server_limit_refits_original_history_and_replaces_learned_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cls: type[OpenAILLM]
) -> None:
    llm = _llm(cls)
    sent = _mock(monkeypatch, llm, _COUNT, "ok", _COUNT.replace("2", "1"), "ok", "ok")
    history = _history()
    output = tmp_path / "lower-limit.atif.jsonl"
    async with trace.capture_run(output):
        for _ in range(3):
            await llm.generate(history)

    assert [len(_urls(body)) for body in sent] == [5, 2, 2, 1, 1]
    assert sent[3]["messages"] == sent[4]["messages"]
    assert _urls(sent[3]) == [_INLINE]
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    notes = [
        r["extension"]["data"]
        for r in rows
        if r["type"] == "extension" and r["extension"]["data"]["kind"] == "model.input_transform"
    ]
    assert [n.get("max_images") for n in notes] == [None, 2, 2, 1, 1]
    assert all(n["images_before"] == 5 for n in notes)
    assert notes[3]["trigger"] == "http_400_image_count"
    assert notes[3]["decisions"] == notes[4]["decisions"]


async def test_auto_uses_sent_count_not_original_when_limit_already_learned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = _llm(GenericLLM)
    sent = _mock(monkeypatch, llm, _COUNT, "ok", _COUNT)
    await _run(llm)
    with pytest.raises(BadRequestError):
        await _run(llm)
    assert [len(_urls(body)) for body in sent] == [5, 2, 2]


@pytest.mark.parametrize("cls", [GenericLLM, HuggingFaceLLM])
@pytest.mark.parametrize("limit", [2, None])
async def test_fixed_or_disabled_do_not_adapt(
    monkeypatch: pytest.MonkeyPatch, cls: type[OpenAILLM], limit: int | None
) -> None:
    llm = _llm(cls, limit)
    sent = _mock(monkeypatch, llm, _COUNT.replace("2", "1"))
    with pytest.raises(BadRequestError):
        await _run(llm)
    assert [len(_urls(body)) for body in sent] == [limit or 5]


@pytest.mark.parametrize(
    "error",
    [
        "invalid request",
        "context length exceeded",
        _COUNT.replace("2", "0"),
        _COUNT.replace("2", "5"),
        "too large",
    ],
)
async def test_auto_only_retries_strictly_smaller_image_count_400(
    monkeypatch: pytest.MonkeyPatch, error: str
) -> None:
    llm = _llm(GenericLLM)
    sent = _mock(monkeypatch, llm, error)
    with pytest.raises(APIStatusError):
        await _run(llm)
    assert len(sent) == 1


@pytest.mark.parametrize("cls", [OpenAILLM, HuggingFaceLLM])
@pytest.mark.parametrize("limit", [2, "auto"])
async def test_no_chat_count_policy_on_openai_or_hf_router(
    monkeypatch: pytest.MonkeyPatch, cls: type[OpenAILLM], limit: MaxPromptImages
) -> None:
    llm = _llm(cls, limit, HUGGINGFACE_BASE_URL)
    sent = _mock(monkeypatch, llm, _COUNT)
    with pytest.raises(BadRequestError):
        await _run(llm)
    assert [len(_urls(body)) for body in sent] == [5]


async def test_failed_retry_does_not_learn_or_retry_again(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = _llm(HuggingFaceLLM)
    sent = _mock(monkeypatch, llm, _COUNT, _COUNT.replace("2", "1"), "ok")
    with pytest.raises(BadRequestError, match="At most 1"):
        await _run(llm)
    await _run(llm)
    assert [len(_urls(body)) for body in sent] == [5, 2, 5]


async def test_failed_lower_retry_retains_learned_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = _llm(GenericLLM)
    sent = _mock(monkeypatch, llm, _COUNT, "ok", _COUNT.replace("2", "1"), "invalid request", "ok")
    await _run(llm)
    with pytest.raises(BadRequestError, match="invalid request"):
        await _run(llm)
    await _run(llm)
    assert [len(_urls(body)) for body in sent] == [5, 2, 2, 1, 2]


async def test_non_dict_message_override_bypasses_auto_but_rejects_fixed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = _llm(GenericLLM)
    sent = _mock(monkeypatch, llm, _COUNT, "ok", "ok")
    await _run(llm)  # Learn a cap before encountering an unsupported override.
    await _run(llm, messages=["not a message object"])
    assert sent[-1]["messages"] == ["not a message object"]

    fixed = _llm(GenericLLM, 2)
    sent = _mock(monkeypatch, fixed)
    with pytest.raises(ModelConfigError, match="max_prompt_images"):
        await _run(fixed, messages=["not a message object"])
    assert not sent


async def test_messages_overrides_only_conflict_with_fixed_cap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    replacement = [
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": _REMOTE}} for _ in range(3)],
        }
    ]
    llm = _llm(GenericLLM)
    sent = _mock(monkeypatch, llm, _COUNT, _COUNT, "ok", "ok", "ok", _COUNT.replace("2", "1"), "ok")
    with pytest.raises(BadRequestError):
        await _run(llm, extra_body={"messages": replacement})
    await _run(llm, messages=replacement)
    text_only = [{"role": "user", "content": "plain text"}]
    output = tmp_path / "overrides.atif.jsonl"
    async with trace.capture_run(output):
        await llm.generate(
            _history(), RequestParams(metadata={"extra_body": {"messages": text_only}})
        )
        await llm.generate(_history(), RequestParams(metadata={"messages": tuple(replacement)}))
    assert "model.input_transform" not in output.read_text()
    assert sent[3]["messages"] == text_only
    with pytest.raises(BadRequestError):
        await _run(llm, extra_body={"messages": replacement})
    await _run(llm, messages=replacement)
    assert [len(_urls(body)) for body in sent] == [3, 3, 2, 0, 3, 3, 2]

    llm = _llm(GenericLLM, 2)
    sent = _mock(monkeypatch, llm, "ok")
    with pytest.raises(ModelConfigError, match="extra_body.messages"):
        await _run(llm, extra_body={"messages": replacement})
    with pytest.raises(ModelConfigError, match="max_prompt_images"):
        await _run(llm, messages=tuple(replacement))
    await _run(llm, messages=replacement)
    assert [len(_urls(body)) for body in sent] == [2]

    llm = _llm(GenericLLM, None)
    sent = _mock(monkeypatch, llm, "ok", "ok")
    await _run(llm, extra_body={"messages": replacement})
    await _run(llm, messages=tuple(replacement))
    assert [len(_urls(body)) for body in sent] == [3, 3]


@pytest.mark.parametrize(
    ("sequence", "streams", "counts", "triggers"),
    [
        (
            (_COUNT, "empty", "ok"),
            [True, True, False],
            [5, 2, 2],
            ["provider", "http_400_image_count", "non_streaming"],
        ),
        (
            ("empty", _COUNT, "ok"),
            [True, False, False],
            [5, 5, 2],
            ["provider", "non_streaming", "http_400_image_count"],
        ),
    ],
)
async def test_nonstreaming_fallback_and_adaptation_are_separate_attempts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sequence: tuple[str, ...],
    streams: list[bool],
    counts: list[int],
    triggers: list[str],
) -> None:
    llm = _llm(GenericLLM)
    sent = _mock(monkeypatch, llm, *sequence, "ok")
    history = _history()
    original = deepcopy(history)
    output = tmp_path / "chat-count.atif.jsonl"
    async with trace.capture_run(output):
        reply = await llm.generate(history)
        await llm.generate(history)
    assert history == original
    assert _urls({"messages": llm.history.get()}) == _urls(sent[0])
    assert reply.first_text() == "OK"
    usage = message_usage_report(reply)
    assert usage and [a.total for a in usage.provider_attempts] == [13]
    assert [b["stream"] for b in sent] == [*streams, True]
    assert [len(_urls(b)) for b in sent] == [*counts, 2]
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    steps = [r["step"] for r in rows if r["type"] == "step"]
    assert len(steps) == 4
    assert all("error" in s for s in steps[:2])
    assert all(s["metrics"]["input_tokens"] == 11 for s in steps[2:])
    notes = [
        r["extension"]["data"]
        for r in rows
        if r["type"] == "extension" and r["extension"]["data"]["kind"] == "model.input_transform"
    ]
    assert [n["trigger"] for n in notes] == [*triggers, "budget"]
    assert [n["attempt"] for n in notes] == [1, 2, 3, 1]
    for note, step, count in zip(notes, steps, [*counts, 2], strict=True):
        assert note["response_id"] == step["metrics"]["response_id"]
        assert (note["images_before"], note["images_after"]) == (5, count)
        assert note.get("max_images") == (2 if count == 2 else None)
    assert _REMOTE not in json.dumps(notes)


@pytest.mark.parametrize(
    ("failure", "streams", "triggers"),
    [
        ("empty", [True, False, True], ["provider", "non_streaming"]),
        ("temporary failure", [True, True, True], ["provider", "provider"]),
    ],
)
async def test_converter_image_losses_follow_the_prepared_payload_on_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    streams: list[bool],
    triggers: list[str],
) -> None:
    # No count budget or router fitter can observe an image lost from assistant history.
    llm = _llm(GenericLLM, limit=None)
    if failure == "temporary failure":
        llm.retry_count = 1
        monkeypatch.setattr(llm, "_retry_wait_seconds", lambda _: 0)
    sent = _mock(monkeypatch, llm, failure, "ok", "ok")
    image = ImageContent(data="aW1hZ2U=", mime_type="image/png")
    text = PromptMessageExtended(role="user", content=[TextContent(text="Describe it.")])
    assistant = PromptMessageExtended(
        role="assistant", content=[TextContent(text="A drawing."), image]
    )
    output = tmp_path / "all-converter-omitted.atif.jsonl"
    async with trace.capture_run(output):
        await llm.generate([assistant, text])
        await llm.generate([text])

    assert [body["stream"] for body in sent] == streams
    assert all(_urls(body) == [] for body in sent)
    assert sent[0]["messages"] == sent[1]["messages"] != sent[2]["messages"]
    provider_notes = []
    steps_by_response = {}
    for line in output.read_text().splitlines():
        row = json.loads(line)
        if row["type"] == "extension":
            data = row["extension"]["data"]
            if data.get("kind") == "model.input_transform" and data.get("stage") == "provider":
                provider_notes.append(data)
        elif row["type"] == "step" and (
            response_id := row["step"].get("metrics", {}).get("response_id")
        ):
            steps_by_response[response_id] = row["step"]
    first, retry = provider_notes
    assert (
        first["request_id"] == retry["request_id"] and first["response_id"] != retry["response_id"]
    )
    for attempt, note, trigger in zip((1, 2), provider_notes, triggers, strict=True):
        assert note["attempt"] == attempt and note["trigger"] == trigger
        assert note["coverage"] == "partial" and note["phase"] == "prepared"
        assert note["converter_image_losses"] == 1
        assert note["occurrence_coverage"] == "partial"
        assert (note["images_before"], note["images_after"], note["wire_images"]) == (0, 0, 0)
        assert note["decisions"] == []
        summary = steps_by_response[note["response_id"]]["extensions"]["ai.fast-agent"][
            "input_images"
        ]
        assert summary["converter_image_losses"] == 1 and summary["omitted"] == 0


@pytest.mark.parametrize("limit", [2, "auto", None])
@pytest.mark.parametrize("url", [None, _ENDPOINT])
async def test_generic_count_only_config_preserves_endpoint(
    monkeypatch: pytest.MonkeyPatch, url: str | None, limit: MaxPromptImages
) -> None:
    if url is None:
        monkeypatch.delenv("GENERIC_BASE_URL", raising=False)
    else:
        monkeypatch.setenv("GENERIC_BASE_URL", url)
    config = Settings(generic=GenericSettings(max_prompt_images=limit))
    llm = GenericLLM(context=Context(config=config), model=_MODEL)
    assert llm._base_url() == (url or DEFAULT_OLLAMA_BASE_URL)
    sent = _mock(monkeypatch, llm, "ok")
    await _run(llm)
    assert [len(_urls(body)) for body in sent] == [2 if limit == 2 else 5]


async def test_generic_count_only_config_merges_nested_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GENERIC__BASE_URL", _ENDPOINT)
    monkeypatch.setenv("GENERIC__MAX_PROMPT_IMAGES", "4")
    config = Settings(generic=GenericSettings(max_prompt_images=2))
    llm = GenericLLM(context=Context(config=config), model=_MODEL)
    assert llm._base_url() == _ENDPOINT
    sent = _mock(monkeypatch, llm, "ok")
    await _run(llm)
    assert [len(_urls(body)) for body in sent] == [2]


@pytest.mark.parametrize(
    "section",
    [
        GenericSettings(),
        GenericSettings(base_url=None),
        GenericSettings(base_url=None, max_prompt_images=2),
        GenericSettings(default_headers={"X-Test": "yes"}, max_prompt_images=None),
    ],
)
async def test_generic_empty_section_preserves_no_endpoint(
    monkeypatch: pytest.MonkeyPatch, section: GenericSettings
) -> None:
    monkeypatch.setenv("GENERIC_BASE_URL", _ENDPOINT)
    llm = GenericLLM(context=Context(config=Settings(generic=section)), model=_MODEL)
    assert llm._base_url() is None


@pytest.mark.parametrize("retry", [False, True])
async def test_stream_failure_after_output_does_not_replay_or_learn(
    monkeypatch: pytest.MonkeyPatch, retry: bool
) -> None:
    llm = _llm(GenericLLM)
    responses = [_COUNT, "ok", "ok"] if retry else ["ok", "ok"]
    sent = _mock(monkeypatch, llm, *responses)
    process = llm._process_stream

    async def fail_after_output(*args: Any) -> None:
        response, _ = await process(*args)
        assert response.choices[0].message.content == "OK"
        raise BadRequestError(
            "after output",
            response=httpx2.Response(400, request=httpx2.Request("POST", _ENDPOINT)),
            body={"message": _COUNT.replace("2", "1")},
        )

    with monkeypatch.context() as patch:
        patch.setattr(llm, "_process_stream", fail_after_output)
        with pytest.raises(BadRequestError, match="after output"):
            await _run(llm)
    await _run(llm)
    assert [len(_urls(body)) for body in sent] == ([5, 2, 5] if retry else [5, 5])
