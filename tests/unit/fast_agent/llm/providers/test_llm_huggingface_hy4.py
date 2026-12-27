"""HF Tencent Hy4 and Hy4-flash contracts exercised through resolution and request shaping."""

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


def _llm(model: str, *, configured_backend: str | None = None) -> HuggingFaceLLM:
    llm = ModelFactory.create_factory(model)(
        agent=LlmAgent(AgentConfig(name="hy4-contract")),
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


@pytest.mark.parametrize(
    ("alias", "expected_model_id"),
    (
        ("hy4", "tencent/Hy4"),
        ("hy4-flash", "tencent/Hy4-flash"),
        ("hy4.1-flash", "tencent/Hy4.1-flash"),
    ),
)
def test_hy4_aliases_resolve_and_shape_default_request(alias: str, expected_model_id: str) -> None:
    llm = _llm(alias)
    request = _request(llm)

    wire_model = request["model"]
    assert isinstance(wire_model, str)
    assert wire_model == expected_model_id or wire_model.startswith(f"{expected_model_id}:")
    assert "max_tokens" not in request
    assert request["reasoning_effort"] == "high"
    assert "extra_body" not in request

    assert llm.model_name is not None
    assert ModelDatabase.get_model_params(llm.model_name) is not None

    hf_entries = ModelSelectionCatalog.list_entries(provider=Provider.HUGGINGFACE)
    matched = [entry for entry in hf_entries if entry.alias == alias]
    if alias == "hy4-flash":
        assert not matched
    else:
        assert [entry.model for entry in matched] == [f"hf.{wire_model}"]


@pytest.mark.parametrize("alias", ("hy4", "hy4-flash", "hy4.1-flash"))
@pytest.mark.parametrize(
    ("setting", "expected_effort"),
    (
        (None, "high"),
        ("high", "high"),
        ("on", "high"),
        ("true", "high"),
        ("none", "none"),
        ("off", "none"),
        ("false", "none"),
    ),
)
def test_hy4_reasoning_wire_contract(alias: str, setting: str | None, expected_effort: str) -> None:
    query = f"?reasoning={setting}" if setting else ""
    request = _request(_llm(f"{alias}{query}"))

    assert request["reasoning_effort"] == expected_effort
    assert "extra_body" not in request
    assert "thinking" not in request


def test_hy41_flash_pins_deepinfra_and_keeps_live_limits() -> None:
    llm = _llm("hy4.1-flash", configured_backend="together")
    assert _request(llm)["model"] == "tencent/Hy4.1-flash:deepinfra"
    assert llm.resolved_model.context_window == 1_048_576
    assert llm.resolved_model.max_output_tokens == 131_072
    assert llm.resolved_model.resolve_ptc_enabled() is True
    assert ModelFactory.resolve_model_spec("hy4.1-flash?ptc=off").resolve_ptc_enabled() is False
    assert _request(_llm("hf.tencent/Hy4.1-flash?reasoning=off"))["reasoning_effort"] == "none"


def test_hy4_explicit_max_tokens_and_ptc_query_override() -> None:
    parsed = ModelFactory.parse_model_spec("hy4-flash?ptc=off")
    assert parsed.query_overrides.ptc is False

    llm = _llm("hy4-flash")
    explicit = _request(llm, RequestParams(max_tokens=4096))
    assert explicit["max_tokens"] == 4096


def test_hy4_preserves_raw_reasoning_for_replay() -> None:
    for alias in ("hy4", "hy4-flash", "hy4.1-flash"):
        llm = _llm(alias)
        assert llm.model_name is not None
        assert llm._preserves_raw_reasoning_history(llm.model_name) is True


@pytest.mark.parametrize(
    ("spec", "expected_wire"),
    (
        ("hf.tencent/hy4:tencent", "tencent/Hy4:tencent"),
        ("hf.tencent/hy4:together", "tencent/Hy4:together"),
        ("hf.tencent/hy4-flash:tencent", "tencent/Hy4-flash:tencent"),
        ("hf.tencent/hy4.1-flash:deepinfra", "tencent/Hy4.1-flash:deepinfra"),
    ),
)
def test_hy4_lowercase_ids_recover_canonical_wire_casing(spec: str, expected_wire: str) -> None:
    request = _request(_llm(spec))
    assert request["model"] == expected_wire
