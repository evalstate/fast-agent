"""Contract tests for inline `?profile=` selection and local path basename fallback."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_agent import LlmAgent
from fast_agent.config import HuggingFaceSettings, Settings
from fast_agent.context import Context
from fast_agent.core.exceptions import ModelConfigError
from fast_agent.core.instruction_utils import build_agent_instruction_context
from fast_agent.llm.model_database import ModelDatabase
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.provider.openai.llm_huggingface import HuggingFaceLLM
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.reasoning_effort import ReasoningEffortSetting
from fast_agent.tools.attach_media import (
    model_supports_attach_media,
    supported_attach_media_mime_types,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_inline_profile_resolves_model_params_and_preserves_wire_name() -> None:
    resolved = ModelFactory.resolve_model_spec(
        "generic./tmp/Qwen4-35B-A3B?profile=qwen/qwen4-35b-a3b&ptc=on&reasoning=high"
    )

    assert resolved.provider is Provider.GENERIC
    assert resolved.wire_model_name == "/tmp/Qwen4-35B-A3B"
    assert resolved.profile_name == "qwen/qwen4-35b-a3b"
    assert resolved.model_params == ModelDatabase.MODELS["qwen/qwen4-35b-a3b"]
    assert resolved.model_params is not None
    assert resolved.model_params.reasoning == "reasoning_content"
    assert resolved.model_config.reasoning_effort == ReasoningEffortSetting(
        kind="effort",
        value="high",
    )
    assert resolved.resolve_ptc_enabled() is True

    model_info = resolved.build_model_info()
    mime_types = supported_attach_media_mime_types(model_info)
    assert "image/png" in mime_types
    assert "image/jpeg" in mime_types
    assert model_supports_attach_media(model_info) is True


def test_inline_profile_with_arbitrary_checkpoint_name_and_streaming_timeout() -> None:
    resolved = ModelFactory.resolve_model_spec(
        "generic.my-lora-ckpt-100?profile=qwen/qwen4-35b-a3b&streaming_timeout=900"
    )

    assert resolved.provider is Provider.GENERIC
    assert resolved.wire_model_name == "my-lora-ckpt-100"
    assert resolved.model_config.streaming_timeout == 900.0
    assert resolved.model_config.streaming_timeout_configured is True
    assert resolved.model_params == ModelDatabase.MODELS["qwen/qwen4-35b-a3b"]


@pytest.mark.parametrize(
    "model_spec",
    [
        "generic./tmp/Qwen4-35B-A3B?profile=nonexistent/model",
        "generic./tmp/Qwen4-35B-A3B?profile=",
        "generic./tmp/Qwen4-35B-A3B?profile=   ",
        "generic./tmp/Qwen4-35B-A3B?profile=qwen/qwen4-35b-a3b?ptc=on",
    ],
)
def test_invalid_or_unknown_profile_raises_model_config_error(model_spec: str) -> None:
    with pytest.raises(ModelConfigError):
        ModelFactory.parse_model_string(model_spec)

    with pytest.raises(ModelConfigError):
        ModelFactory.resolve_model_spec(model_spec)


def test_overlay_inline_profile_override_preserves_overlay_metadata_and_wire_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_home = tmp_path / ".fast-agent"
    overlays_dir = env_home / "model-overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    (overlays_dir / "my-overlay.yaml").write_text(
        """name: my-overlay
provider: generic
model: my-served-checkpoint
profile: thinkingmachines/inkling-2-mini
connection:
  base_url: http://localhost:8000/v1
metadata:
  context_window: 65536
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("FAST_AGENT_HOME", str(env_home))
    monkeypatch.chdir(tmp_path)

    resolved = ModelFactory.resolve_model_spec("my-overlay?profile=qwen/qwen4-35b-a3b")
    qwen4_params = ModelDatabase.MODELS["qwen/qwen4-35b-a3b"]

    assert resolved.source == "overlay"
    assert resolved.wire_model_name == "my-served-checkpoint"
    assert resolved.profile_name == "qwen/qwen4-35b-a3b"
    assert resolved.model_params is not None
    assert resolved.model_params.context_window == 65536
    assert resolved.model_params.tokenizes == qwen4_params.tokenizes
    assert resolved.model_params.json_mode == qwen4_params.json_mode
    assert resolved.model_params.reasoning_effort_spec == qwen4_params.reasoning_effort_spec


@pytest.mark.parametrize(
    "model_spec",
    [
        "generic.my-kimi?profile=moonshotai/kimi-k2.5&instant=on",
        "generic.my-kimi?profile=hf.moonshotai/kimi-k2.5&instant=on",
    ],
)
def test_instant_query_validation_accepts_kimi_profile(model_spec: str) -> None:
    resolved = ModelFactory.resolve_model_spec(model_spec)
    assert resolved.wire_model_name == "my-kimi"
    assert resolved.model_config.reasoning_effort == ReasoningEffortSetting(
        kind="toggle",
        value=False,
    )


def test_instant_query_validation_rejects_non_kimi_profile() -> None:
    with pytest.raises(ModelConfigError, match="Instant mode is only supported"):
        ModelFactory.resolve_model_spec("generic.my-model?profile=qwen/qwen4-35b-a3b&instant=on")


def test_huggingface_custom_endpoint_with_inline_profile_shapes_qwen4_request() -> None:
    llm = ModelFactory.create_factory(
        "hf./tmp/Qwen4-35B-A3B?profile=qwen/qwen4-35b-a3b&reasoning=xhigh"
    )(
        agent=LlmAgent(AgentConfig(name="hf-profile-contract")),
        context=Context(
            config=Settings(
                hf=HuggingFaceSettings(
                    base_url="https://example.endpoints.huggingface.cloud/v1",
                )
            )
        ),
    )
    assert isinstance(llm, HuggingFaceLLM)

    request = llm._prepare_api_request(
        [{"role": "user", "content": "hello"}],
        None,
        llm.default_request_params,
    )
    assert request["model"] == "/tmp/Qwen4-35B-A3B"
    assert "reasoning_effort" not in request
    assert request["extra_body"] == {
        "chat_template_kwargs": {
            "preserve_thinking": True,
            "reasoning_effort": "xhigh",
        }
    }


def test_generic_local_path_basename_fallback() -> None:
    resolved = ModelFactory.resolve_model_spec("generic./tmp/Qwen4-35B-A3B?ptc=on")
    assert resolved.wire_model_name == "/tmp/Qwen4-35B-A3B"
    assert resolved.model_params == ModelDatabase.MODELS["qwen/qwen4-35b-a3b"]
    assert resolved.resolve_ptc_enabled() is True

    unknown = ModelFactory.resolve_model_spec("generic.custom-thinking-model")
    assert unknown.wire_model_name == "custom-thinking-model"
    assert unknown.model_params is None

    internal_collision = ModelFactory.resolve_model_spec("generic./tmp/silent")
    assert internal_collision.wire_model_name == "/tmp/silent"
    assert internal_collision.model_params is None


def test_instruction_context_resolves_model_specific_from_inline_profile_before_llm_attach() -> (
    None
):
    profile_model = next(
        key for key, params in ModelDatabase.MODELS.items() if params.model_specific
    )
    expected = ModelDatabase.MODELS[profile_model].model_specific

    agent = LlmAgent(
        AgentConfig(
            name="pre-attach-profile",
            model=f"generic.my-checkpoint?profile={profile_model}",
        )
    )
    context = build_agent_instruction_context(agent)
    assert context["model_specific"] == expected

    invalid_agent = LlmAgent(
        AgentConfig(
            name="pre-attach-invalid-profile",
            model="generic.my-checkpoint?profile=nonexistent/model",
        )
    )
    invalid_context = build_agent_instruction_context(invalid_agent)
    assert invalid_context["model_specific"] == ""


def test_hf_routed_model_with_inline_profile_replays_reasoning_content_on_turn_2() -> None:
    from typing import Any, cast

    from mcp.types import TextContent

    from fast_agent.constants import REASONING
    from fast_agent.mcp.prompt import Prompt
    from fast_agent.types import PromptMessageExtended

    llm = ModelFactory.create_factory("hf.my-org/my-qwen:novita?profile=qwen/qwen4-35b-a3b")(
        agent=LlmAgent(AgentConfig(name="hf-novita-profile")),
        context=Context(),
    )
    assert isinstance(llm, HuggingFaceLLM)

    turn1 = PromptMessageExtended(
        role="assistant",
        content=[TextContent(type="text", text="first reply")],
        channels={REASONING: [TextContent(type="text", text="step 1 thought")]},
    )
    provider_msgs = llm._convert_extended_messages_to_provider(
        [Prompt.user("hi"), turn1, Prompt.user("next")]
    )
    request = llm._prepare_api_request(
        provider_msgs,
        tools=None,
        request_params=llm.default_request_params,
    )
    assert request["model"] == "my-org/my-qwen:novita"
    outbound_assistants = [
        cast("dict[str, Any]", msg) for msg in request["messages"] if msg.get("role") == "assistant"
    ]
    assert len(outbound_assistants) == 1
    assert outbound_assistants[0]["reasoning_content"] == "step 1 thought"


def test_session_hydrator_preserves_inline_profile_query_on_overlay_restore(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_agent.session.hydrator import SessionHydrator
    from fast_agent.session.snapshot import SessionAgentSnapshot, SessionModelOverlayRef

    env_home = tmp_path / ".fast-agent"
    overlays_dir = env_home / "model-overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = overlays_dir / "my-overlay.yaml"
    manifest_path.write_text(
        """name: my-overlay
provider: generic
model: my-served-checkpoint
connection:
  base_url: http://localhost:8000/v1
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("FAST_AGENT_HOME", str(env_home))
    monkeypatch.chdir(tmp_path)

    hydrator = SessionHydrator()
    agent = LlmAgent(AgentConfig(name="hydrated-agent"))
    snapshot = SessionAgentSnapshot(
        model_spec="my-overlay?profile=qwen/qwen4-35b-a3b",
        model_overlay_refs=[SessionModelOverlayRef(ref=str(manifest_path))],
    )
    warnings: list = []

    restored_spec = hydrator._resolve_overlay_model_spec(
        agent=agent,
        agent_name="hydrated-agent",
        agent_snapshot=snapshot,
        warnings=warnings,
    )
    assert warnings == []
    assert restored_spec == "my-overlay?profile=qwen/qwen4-35b-a3b"


def test_generic_local_path_overlay_with_partial_metadata_preserves_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_home = tmp_path / ".fast-agent"
    overlays_dir = env_home / "model-overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    (overlays_dir / "local-qwen.yaml").write_text(
        """name: local-qwen
provider: generic
model: /tmp/Qwen4-35B-A3B
connection:
  base_url: http://localhost:8000/v1
metadata:
  context_window: 8192
  tokenizes:
    - text/plain
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("FAST_AGENT_HOME", str(env_home))
    monkeypatch.chdir(tmp_path)

    resolved = ModelFactory.resolve_model_spec("local-qwen")
    assert resolved.wire_model_name == "/tmp/Qwen4-35B-A3B"
    assert resolved.model_params is not None
    assert resolved.model_params.context_window == 8192
    assert resolved.model_params.tokenizes == ["text/plain"]
    assert resolved.model_params.reasoning == "reasoning_content"


def test_unprofiled_generic_overlay_with_explicit_limits_replays_reasoning_content(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from typing import Any, cast

    from mcp.types import TextContent

    from fast_agent.constants import REASONING
    from fast_agent.llm.provider.openai.llm_generic import GenericLLM
    from fast_agent.mcp.prompt import Prompt
    from fast_agent.types import PromptMessageExtended

    env_home = tmp_path / ".fast-agent"
    overlays_dir = env_home / "model-overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    (overlays_dir / "custom-local.yaml").write_text(
        """name: custom-local
provider: generic
model: custom-unprofiled-ckpt
connection:
  base_url: http://localhost:8000/v1
metadata:
  context_window: 8192
  max_output_tokens: 2048
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("FAST_AGENT_HOME", str(env_home))
    monkeypatch.chdir(tmp_path)

    llm = ModelFactory.create_factory("custom-local")(
        agent=LlmAgent(AgentConfig(name="custom-local-agent")),
        context=Context(),
    )
    assert isinstance(llm, GenericLLM)

    turn1 = PromptMessageExtended(
        role="assistant",
        content=[TextContent(type="text", text="done")],
        channels={REASONING: [TextContent(type="text", text="thinking step")]},
    )
    provider_msgs = llm._convert_extended_messages_to_provider(
        [Prompt.user("hi"), turn1, Prompt.user("again")]
    )
    assistants = [
        cast("dict[str, Any]", msg) for msg in provider_msgs if msg.get("role") == "assistant"
    ]
    assert len(assistants) == 1
    assert assistants[0]["reasoning_content"] == "thinking step"


def test_non_opaque_overlay_profile_and_explicit_profile_precedence_for_instant(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_home = tmp_path / ".fast-agent"
    overlays_dir = env_home / "model-overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    (overlays_dir / "kimi-overlay.yaml").write_text(
        """name: kimi-overlay
provider: generic
model: my-endpoint
profile: moonshotai/kimi-k2.5
connection:
  base_url: http://localhost:8000/v1
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("FAST_AGENT_HOME", str(env_home))
    monkeypatch.chdir(tmp_path)

    resolved = ModelFactory.resolve_model_spec("kimi-overlay?instant=on")
    assert resolved.model_config.reasoning_effort == ReasoningEffortSetting(
        kind="toggle",
        value=False,
    )

    with pytest.raises(ModelConfigError, match="Instant mode is only supported"):
        ModelFactory.resolve_model_spec(
            "generic.moonshotai/kimi-k2.5?profile=qwen/qwen4-35b-a3b&instant=on"
        )


def test_hf_inline_profile_takes_precedence_over_wire_name_route_profile() -> None:
    llm = ModelFactory.create_factory(
        "hf.moonshotai/kimi-k2.5?profile=qwen/qwen4-35b-a3b&reasoning=high"
    )(
        agent=LlmAgent(AgentConfig(name="hf-profile-precedence")),
        context=Context(
            config=Settings(
                hf=HuggingFaceSettings(
                    base_url="https://example.endpoints.huggingface.cloud/v1",
                )
            )
        ),
    )
    assert isinstance(llm, HuggingFaceLLM)

    request = llm._prepare_api_request(
        [{"role": "user", "content": "hello"}],
        None,
        llm.default_request_params,
    )
    assert request["model"] == "moonshotai/kimi-k2.5"
    assert request["extra_body"] == {
        "chat_template_kwargs": {
            "preserve_thinking": True,
            "reasoning_effort": "high",
        }
    }

    non_reasoning_llm = ModelFactory.create_factory(
        "hf.qwen/qwen4-35b-a3b?profile=deepseek-ai/deepseek-v3.1"
    )(
        agent=LlmAgent(AgentConfig(name="hf-profile-suppresses-wire-route")),
        context=Context(
            config=Settings(
                hf=HuggingFaceSettings(
                    base_url="https://example.endpoints.huggingface.cloud/v1",
                )
            )
        ),
    )
    assert isinstance(non_reasoning_llm, HuggingFaceLLM)
    non_reasoning_request = non_reasoning_llm._prepare_api_request(
        [{"role": "user", "content": "hello"}],
        None,
        non_reasoning_llm.default_request_params,
    )
    assert non_reasoning_request["model"] == "qwen/qwen4-35b-a3b"
    assert "extra_body" not in non_reasoning_request


def test_instruction_context_profile_suppresses_wire_model_specific_before_and_after_attach() -> (
    None
):
    model_spec = "generic.gpt-5.3-codex?profile=qwen/qwen4-35b-a3b"
    assert ModelDatabase.get_model_specific("gpt-5.3-codex")
    assert ModelDatabase.MODELS["qwen/qwen4-35b-a3b"].model_specific is None

    agent = LlmAgent(AgentConfig(name="codex-as-qwen4", model=model_spec))
    pre_context = build_agent_instruction_context(agent)
    assert pre_context["model_specific"] == ""

    llm = ModelFactory.create_factory(model_spec)(agent=agent, context=Context())
    agent._llm = llm
    post_context = build_agent_instruction_context(agent)
    assert post_context["model_specific"] == ""


def test_remote_multi_slash_id_is_not_local_path_while_windows_gguf_path_matches() -> None:
    remote = ModelFactory.resolve_model_spec("generic.accounts/fireworks/models/qwen4-35b-a3b")
    assert remote.wire_model_name == "accounts/fireworks/models/qwen4-35b-a3b"
    assert remote.model_params is None

    win_path = r"C:\models\Qwen4-35B-A3B-Q4_K_M.gguf"
    win_resolved = ModelFactory.resolve_model_spec(f"generic.{win_path}")
    assert win_resolved.wire_model_name == win_path
    assert win_resolved.model_params == ModelDatabase.MODELS["qwen/qwen4-35b-a3b"]


def test_provider_only_generic_with_profile_preserves_profile_model_params() -> None:
    from fast_agent.llm.provider.openai.llm_generic import GenericLLM

    llm = ModelFactory.create_factory("generic?profile=qwen/qwen4-35b-a3b")(
        agent=LlmAgent(AgentConfig(name="provider-only-generic")),
        context=Context(),
    )
    assert isinstance(llm, GenericLLM)
    assert llm.resolved_model.model_params == ModelDatabase.MODELS["qwen/qwen4-35b-a3b"]
    assert llm.resolved_model.wire_model_name == llm.model_name


@pytest.mark.parametrize(
    ("model_spec", "expected_effort"),
    [
        ("generic./tmp/Qwen4-35B-A3B?profile=qwen/qwen4-35b-a3b&reasoning=xhigh", "xhigh"),
        ("generic./tmp/Qwen4-35B-A3B?profile=qwen/qwen4-35b-a3b", "high"),
        ("generic./tmp/Qwen4-35B-A3B", "high"),
        ("generic.Qwen/Qwen4-35B-A3B-FP8", "high"),
        ("generic.Qwen/Qwen4-35B-A3B-FP8?reasoning=low", "low"),
        ("generic.Qwen/Qwen4-35B-A3B-FP8?reasoning=high", "high"),
        ("generic.Qwen/Qwen4-35B-A3B-FP8?reasoning=xhigh", "xhigh"),
        ("generic.Qwen/Qwen4-35B-A3B-FP8?reasoning=off", "off"),
    ],
)
def test_generic_qwen4_shapes_custom_endpoint_reasoning_kwargs(
    model_spec: str,
    expected_effort: str,
) -> None:
    from fast_agent.llm.provider.openai.llm_generic import GenericLLM

    llm = ModelFactory.create_factory(model_spec)(
        agent=LlmAgent(AgentConfig(name="generic-qwen4")),
        context=Context(),
    )
    assert isinstance(llm, GenericLLM)
    request = llm._prepare_api_request(
        [{"role": "user", "content": "hello"}],
        None,
        llm.default_request_params,
    )
    assert "reasoning_effort" not in request
    assert request["extra_body"] == {
        "chat_template_kwargs": {
            "preserve_thinking": True,
            "reasoning_effort": expected_effort,
        }
    }
    assert llm._preserves_raw_reasoning_history(llm.default_request_params.model or "") is True


def test_custom_base_url_openai_qwen4_shapes_reasoning_and_overlay_reasoning_field_wins(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_agent.config import OpenAISettings
    from fast_agent.llm.provider.openai.llm_openai import OpenAILLM

    custom_ctx = Context(
        config=Settings(openai=OpenAISettings(base_url="https://vllm.example.com/v1"))
    )
    llm = ModelFactory.create_factory("openai.Qwen/Qwen4-35B-A3B-FP8?reasoning=xhigh")(
        agent=LlmAgent(AgentConfig(name="openai-custom-qwen4")),
        context=custom_ctx,
    )
    assert isinstance(llm, OpenAILLM)
    request = llm._prepare_api_request(
        [{"role": "user", "content": "hello"}],
        None,
        llm.default_request_params,
    )
    assert "reasoning_effort" not in request
    assert request["extra_body"] == {
        "chat_template_kwargs": {
            "preserve_thinking": True,
            "reasoning_effort": "xhigh",
        }
    }
    assert llm._preserves_raw_reasoning_history("Qwen/Qwen4-35B-A3B-FP8") is True

    # Explicit overlay connection.reasoning_field takes precedence over custom-endpoint shaping
    overlays_dir = tmp_path / ".fast-agent" / "model-overlays"
    overlays_dir.mkdir(parents=True)
    (overlays_dir / "qwen4_custom_field.yaml").write_text(
        """name: qwen4_custom_field
provider: generic
model: Qwen/Qwen4-35B-A3B-FP8
connection:
  reasoning_field: custom_effort
defaults:
  reasoning: low
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("FAST_AGENT_HOME", str(tmp_path / ".fast-agent"))
    monkeypatch.chdir(tmp_path)
    overlay_llm = ModelFactory.create_factory("qwen4_custom_field")(
        agent=LlmAgent(AgentConfig(name="overlay-field-wins")),
        context=Context(),
    )
    assert isinstance(overlay_llm, OpenAILLM)
    overlay_req = overlay_llm._prepare_api_request(
        [{"role": "user", "content": "hello"}],
        None,
        overlay_llm.default_request_params,
    )
    assert overlay_req["extra_body"] == {"custom_effort": "low"}
    assert "chat_template_kwargs" not in overlay_req["extra_body"]


def test_profile_passthrough_does_not_fall_back_to_wire_model_vision_capabilities() -> None:
    resolved = ModelFactory.resolve_model_spec("generic.Qwen/Qwen4-35B-A3B?profile=passthrough")
    info = resolved.build_model_info()
    assert info is not None
    assert info.supports_vision is False
    assert info.supports_mime("image/jpeg") is False
    assert info.supports_mime("image/png") is False
    assert info.supports_text is True

    vision_resolved = ModelFactory.resolve_model_spec(
        "generic./tmp/Qwen4-35B-A3B?profile=qwen/qwen4-35b-a3b"
    )
    vision_info = vision_resolved.build_model_info()
    assert vision_info is not None
    assert vision_info.supports_vision is True
    assert vision_info.supports_mime("image/jpeg") is True


@pytest.mark.parametrize(
    "model_spec",
    [
        "generic.ggml-org/Inkling-2-Mini-GGUF:IQ4_NL",
        "openresponses.ggml-org/Inkling-2-Mini-GGUF:IQ4_NL",
    ],
)
def test_gguf_repo_quant_aliases_match_model_database_on_generic_and_openresponses(
    model_spec: str,
) -> None:
    resolved = ModelFactory.resolve_model_spec(model_spec)
    assert resolved.wire_model_name == "ggml-org/Inkling-2-Mini-GGUF:IQ4_NL"
    assert resolved.model_params == ModelDatabase.MODELS["thinkingmachines/inkling-2-mini"]


def test_generic_gguf_inkling2_shapes_custom_endpoint_reasoning_and_hf_route_unaffected() -> None:
    from fast_agent.llm.provider.openai.llm_generic import GenericLLM

    llm = ModelFactory.create_factory("generic.ggml-org/Inkling-2-Mini-GGUF:IQ4_NL?reasoning=high")(
        agent=LlmAgent(AgentConfig(name="generic-inkling2")),
        context=Context(),
    )
    assert isinstance(llm, GenericLLM)
    req = llm._prepare_api_request(
        [{"role": "user", "content": "hello"}],
        None,
        llm.default_request_params,
    )
    assert req["reasoning_effort"] == "high"

    # HF :backend suffix must remain unaffected by GGUF quant-tag matching
    hf_resolved = ModelFactory.resolve_model_spec("hf.Qwen/Qwen4-35B-A3B-FP8:novita")
    assert hf_resolved.wire_model_name == "Qwen/Qwen4-35B-A3B-FP8:novita"
    assert hf_resolved.model_params == ModelDatabase.MODELS["qwen/qwen4-35b-a3b-fp8"]
