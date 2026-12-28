"""HF Qwen4-35B-A3B contract exercised through resolution and request shaping."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_agent import LlmAgent
from fast_agent.config import HuggingFaceSettings, Settings
from fast_agent.context import Context
from fast_agent.llm.model_database import ModelDatabase
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.provider.openai.llm_huggingface import HuggingFaceLLM
from fast_agent.llm.provider_types import Provider

if TYPE_CHECKING:
    from fast_agent.types import RequestParams


def _llm(model: str, *, base_url: str | None = None) -> HuggingFaceLLM:
    llm = ModelFactory.create_factory(model)(
        agent=LlmAgent(AgentConfig(name="qwen4-contract")),
        context=Context(config=Settings(hf=HuggingFaceSettings(base_url=base_url))),
    )
    assert isinstance(llm, HuggingFaceLLM)
    return llm


def _request(llm: HuggingFaceLLM, params: RequestParams | None = None) -> dict[str, object]:
    return llm._prepare_api_request(
        [{"role": "user", "content": "hello"}],
        None,
        params or llm.default_request_params,
    )


@pytest.mark.parametrize(
    ("spec", "expected_wire"),
    (
        ("hf.Qwen/Qwen4-35B-A3B", "Qwen/Qwen4-35B-A3B"),
        ("hf.qwen/qwen4-35b-a3b", "Qwen/Qwen4-35B-A3B"),
        ("hf.Qwen/Qwen4-35B-A3B-FP8", "Qwen/Qwen4-35B-A3B-FP8"),
        ("hf.qwen/qwen4-35b-a3b-fp8", "Qwen/Qwen4-35B-A3B-FP8"),
    ),
)
def test_qwen4_default_request_and_wire_casing(spec: str, expected_wire: str) -> None:
    llm = _llm(spec, base_url="https://example.endpoints.huggingface.cloud/v1")
    request = _request(llm)

    assert request["model"] == expected_wire
    assert "max_tokens" not in request
    assert "reasoning_effort" not in request
    assert request["extra_body"] == {
        "chat_template_kwargs": {
            "preserve_thinking": True,
            "reasoning_effort": "high",
        }
    }

    assert llm.model_name is not None
    params = ModelDatabase.get_model_params(llm.model_name)
    assert params is not None
    assert params.context_window == 1_048_576
    assert params.max_output_tokens == 131_072
    assert params.json_mode == "object"
    assert params.structured_tool_policy == "defer"
    assert params.shell_tool_profile is None
    assert params.reasoning == "reasoning_content"
    assert params.default_provider is Provider.HUGGINGFACE
    assert params.default_temperature == 1.0
    assert params.ptc_enabled is True
    assert "image/png" in params.tokenizes
    assert "video/mp4" in params.tokenizes
    assert llm._preserves_raw_reasoning_history(llm.model_name) is True


@pytest.mark.parametrize(
    ("query", "expected_effort"),
    (
        ("?reasoning=off", "off"),
        ("?reasoning=low", "low"),
        ("?reasoning=high", "high"),
        ("?reasoning=xhigh", "xhigh"),
    ),
)
def test_qwen4_reasoning_efforts_map_to_chat_template_kwargs(
    query: str, expected_effort: str
) -> None:
    llm = _llm(
        f"hf.Qwen/Qwen4-35B-A3B-FP8{query}",
        base_url="https://example.endpoints.huggingface.cloud/v1",
    )
    request = _request(llm)
    assert "reasoning_effort" not in request
    assert request["extra_body"] == {
        "chat_template_kwargs": {
            "preserve_thinking": True,
            "reasoning_effort": expected_effort,
        }
    }


@pytest.mark.parametrize(
    ("query", "expected_effort"),
    (
        ("", "high"),
        ("?reasoning=off", "none"),
        ("?reasoning=low", "low"),
        ("?reasoning=high", "high"),
        ("?reasoning=xhigh", "xhigh"),
    ),
)
def test_qwen4_hf_router_uses_top_level_reasoning_effort(query: str, expected_effort: str) -> None:
    llm = _llm(f"hf.Qwen/Qwen4-35B-A3B:primeintellect{query}")
    request = _request(llm)
    assert request["model"] == "Qwen/Qwen4-35B-A3B:primeintellect"
    assert request["reasoning_effort"] == expected_effort
    assert "extra_body" not in request


@pytest.mark.parametrize("model", ("hf.qwen/qwen4-35b-a3b", "hf.qwen/qwen4-35b-a3b-fp8"))
def test_qwen4_ptc_enabled_by_default_and_query_override(model: str) -> None:
    assert ModelFactory.resolve_model_spec(model).resolve_ptc_enabled() is True
    assert ModelFactory.resolve_model_spec(f"{model}?ptc=off").resolve_ptc_enabled() is False
