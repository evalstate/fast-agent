"""HF Amazon Ergo (Amazon Bedrock) contract exercised through resolution and request shaping."""

from __future__ import annotations

import pytest

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_agent import LlmAgent
from fast_agent.config import HuggingFaceSettings, Settings
from fast_agent.context import Context
from fast_agent.llm.model_database import ModelDatabase
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.model_selection import ModelSelectionCatalog
from fast_agent.llm.provider.openai.llm_huggingface import HuggingFaceLLM
from fast_agent.llm.provider_types import Provider
from fast_agent.types import RequestParams
from fast_agent.ui.model_picker_common import build_snapshot, model_options_for_provider


def _llm(model: str, *, configured_backend: str | None = None) -> HuggingFaceLLM:
    llm = ModelFactory.create_factory(model)(
        agent=LlmAgent(AgentConfig(name="ergo-contract")),
        context=Context(
            config=Settings(hf=HuggingFaceSettings(default_provider=configured_backend))
        ),
    )
    assert isinstance(llm, HuggingFaceLLM)
    return llm


def _request(llm: HuggingFaceLLM, params: RequestParams | None = None) -> dict[str, object]:
    return llm._prepare_api_request(
        [{"role": "user", "content": "hello"}],
        None,
        params or llm.default_request_params,
    )


def test_ergo_alias_resolves_and_shapes_default_request() -> None:
    llm = _llm("ergo")
    request = _request(llm)

    assert request["model"] == "Amazon-FMR/Ergo:amazon-bedrock"
    assert "max_tokens" not in request
    assert "reasoning_effort" not in request
    assert "extra_body" not in request

    assert llm.model_name is not None
    params = ModelDatabase.get_model_params(llm.model_name)
    assert params is not None
    assert params.context_window == 1_048_576
    assert params.max_output_tokens == 131_072
    assert params.json_mode == "schema"
    assert params.structured_tool_policy == "defer"
    assert params.reasoning == "reasoning_content"
    assert params.reasoning_effort_spec is None
    assert params.ptc_enabled is False
    assert params.default_provider is Provider.HUGGINGFACE
    assert "text/plain" in params.tokenizes
    assert "image/png" not in params.tokenizes
    assert "application/pdf" not in params.tokenizes


def test_ergo_appears_at_top_of_hf_model_picker() -> None:
    hf_entries = ModelSelectionCatalog.list_entries(provider=Provider.HUGGINGFACE)
    assert hf_entries
    assert hf_entries[0].alias == "ergo"
    assert hf_entries[0].model == "hf.Amazon-FMR/Ergo:amazon-bedrock"

    options = model_options_for_provider(build_snapshot(), Provider.HUGGINGFACE, source="curated")
    assert options
    assert options[0].preset_token == "ergo"
    assert options[0].spec == "hf.Amazon-FMR/Ergo:amazon-bedrock"


def test_ergo_explicit_max_tokens_and_clamping() -> None:
    llm = _llm("ergo")
    explicit = _request(llm, RequestParams(max_tokens=4096))
    assert explicit["max_tokens"] == 4096

    clamped = _request(_llm("ergo?max_tokens=200000"))
    assert clamped["max_tokens"] == 131_072


def test_ergo_preserves_raw_reasoning_for_replay() -> None:
    llm = _llm("ergo")
    assert llm.model_name is not None
    assert llm._preserves_raw_reasoning_history(llm.model_name) is True
    assert llm._reasoning_display_enabled() is True


@pytest.mark.parametrize(
    ("spec", "expected_wire"),
    (
        ("hf.amazon-fmr/ergo:amazon-bedrock", "Amazon-FMR/Ergo:amazon-bedrock"),
        ("hf.amazon-fmr/ergo", "Amazon-FMR/Ergo"),
    ),
)
def test_ergo_lowercase_ids_recover_canonical_wire_casing(spec: str, expected_wire: str) -> None:
    request = _request(_llm(spec))
    assert request["model"] == expected_wire
