import json

import httpx2
import pytest
from mcp.types import TextContent
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion

from fast_agent.config import HuggingFaceSettings, Settings
from fast_agent.constants import FAST_AGENT_USAGE
from fast_agent.context import Context
from fast_agent.llm.provider.openai.llm_huggingface import HUGGINGFACE_BASE_URL, HuggingFaceLLM
from fast_agent.llm.usage_tracking import UsageReport
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended

_DEEPSEEK = "deepseek-ai/DeepSeek-V4.1-Flash-1017:together"
_USAGE = {"prompt_tokens": 288, "completion_tokens": 3, "total_tokens": 291}
_COST = 0.00009


def _completion(model: str, usage: dict[str, object]) -> dict[str, object]:
    return {
        "id": "hf-test",
        "created": 0,
        "model": model,
        "object": "chat.completion",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}
        ],
        "usage": usage,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "use_fallback"),
    [
        pytest.param(_DEEPSEEK, False, id="sdk-stream"),
        pytest.param("thinkingmachines/Inkling-2-Small:deepinfra", False, id="manual-stream"),
        pytest.param(_DEEPSEEK, True, id="non-streaming-fallback"),
    ],
)
async def test_hf_router_reported_cost_reaches_usage_channel(
    monkeypatch: pytest.MonkeyPatch, model: str, use_fallback: bool
) -> None:
    llm = HuggingFaceLLM(context=Context(config=Settings()), model=model)
    request_modes: list[bool] = []
    usage: dict[str, object] = {
        **_USAGE,
        "cost": _COST,
        "cost_details": {"upstream_inference_cost": 0.00008},
    }

    def respond(request: httpx2.Request) -> httpx2.Response:
        args = json.loads(request.content)
        request_modes.append(args["stream"])
        if not args["stream"]:
            return httpx2.Response(200, json=_completion(model, usage))
        chunks = []
        if not use_fallback:
            common = {
                "id": "hf-test",
                "created": 0,
                "model": model,
                "object": "chat.completion.chunk",
            }
            chunks = [
                {
                    **common,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": "OK"},
                            "finish_reason": "stop",
                        }
                    ],
                },
                {**common, "choices": [], "usage": usage},
            ]
        sse = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, text=sse)

    client = AsyncOpenAI(
        api_key="unused-offline",
        base_url=HUGGINGFACE_BASE_URL,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
    )
    monkeypatch.setattr(llm, "_openai_client", lambda: client)
    response = await llm.generate(
        [PromptMessageExtended(role="user", content=[TextContent(type="text", text="Say OK.")])]
    )

    assert request_modes == ([True, False] if use_fallback else [True])
    assert response.first_text() == "OK"
    [block] = (response.channels or {})[FAST_AGENT_USAGE]
    assert isinstance(block, TextContent)
    [attempt] = UsageReport.model_validate_json(block.text).provider_attempts
    assert attempt.total == 291
    assert attempt.cost_usd == _COST


@pytest.mark.parametrize(
    ("cost_fields", "base_url", "expected"),
    [
        pytest.param({"cost": 0}, HUGGINGFACE_BASE_URL, 0, id="free"),
        pytest.param({}, HUGGINGFACE_BASE_URL, None, id="absent"),
        pytest.param({"cost": None}, HUGGINGFACE_BASE_URL, None, id="null"),
        pytest.param({"cost": True}, HUGGINGFACE_BASE_URL, None, id="bool"),
        pytest.param({"cost": "0.01"}, HUGGINGFACE_BASE_URL, None, id="string"),
        pytest.param({"cost": -1}, HUGGINGFACE_BASE_URL, None, id="negative"),
        pytest.param({"cost": float("inf")}, HUGGINGFACE_BASE_URL, None, id="infinite"),
        pytest.param({"cost": float("nan")}, HUGGINGFACE_BASE_URL, None, id="nan"),
        pytest.param({"cost": _COST}, "https://custom.example/v1", None, id="custom-endpoint"),
    ],
)
def test_hf_cost_is_optional_without_losing_token_usage(
    cost_fields: dict[str, object], base_url: str, expected: float | None
) -> None:
    llm = HuggingFaceLLM(
        context=Context(config=Settings(hf=HuggingFaceSettings(base_url=base_url))), model=_DEEPSEEK
    )
    completion = ChatCompletion.model_validate(_completion(_DEEPSEEK, {**_USAGE, **cost_fields}))

    llm._track_openai_response_usage(completion, _DEEPSEEK)

    [turn] = llm.usage_accumulator.turns
    assert turn.total == 291
    assert turn.cost_usd == expected
