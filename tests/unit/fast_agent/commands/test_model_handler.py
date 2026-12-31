from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_agent import LlmAgent
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.commands.context import CommandContext
from fast_agent.commands.handlers.model import (
    handle_model_fast,
    handle_model_reasoning,
    handle_model_status,
    handle_model_switch,
    handle_model_task_budget,
    handle_model_verbosity,
    handle_model_web_fetch,
    handle_model_web_search,
    handle_model_x_search,
)
from fast_agent.commands.handlers.sessions import apply_session_new_history_reset
from fast_agent.commands.results import CommandOutcome
from fast_agent.config import CompactionSettings, Settings, ShellSettings
from fast_agent.context import Context
from fast_agent.core.exceptions import ModelConfigError
from fast_agent.interfaces import FastAgentLLMProtocol
from fast_agent.llm.compaction_support import CompactAt, CompactionSupport
from fast_agent.llm.model_database import ModelParameters
from fast_agent.llm.model_factory import ModelConfig, ModelFactory
from fast_agent.llm.model_info import ModelInfo
from fast_agent.llm.model_overlays import LoadedModelOverlay, ModelOverlayManifest
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.reasoning_effort import ReasoningEffortSetting, ReasoningEffortSpec
from fast_agent.llm.request_params import RequestParams
from fast_agent.llm.resolved_model import ResolvedModelSpec, resolve_base_model_params
from fast_agent.llm.task_budget import format_task_budget_tokens
from fast_agent.llm.text_verbosity import TextVerbositySpec
from fast_agent.llm.usage_tracking import UsageAccumulator
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.provider_management import ProviderManagedMCPAttachment, ProviderManagedMCPState
from fast_agent.mcp_server_registry import ServerRegistry
from fast_agent.ptc import PTC_BATCHING_INSTRUCTION, PTC_TOOL_NAME
from fast_agent.session import SessionManager
from tests.support.command_stubs import StubCommandIO as _StubIO


def _build_overlay(
    name: str,
    *,
    provider: Provider,
    model_name: str,
) -> LoadedModelOverlay:
    return LoadedModelOverlay(
        manifest=ModelOverlayManifest.model_validate(
            {
                "name": name,
                "provider": provider.value,
                "model": model_name,
                "picker": {"label": name},
            }
        ),
        manifest_path=Path(f"/tmp/{name}.yaml"),
    )


class _StubLLM:
    compaction_support = CompactionSupport.CLIENT
    compact_at_override: CompactAt | None = None
    default_compact_at: CompactAt | None = None
    usage_accumulator: UsageAccumulator | None = None

    def __init__(
        self,
        model_name: str,
        *,
        web_search_supported: bool = False,
        x_search_supported: bool = False,
        web_fetch_supported: bool = False,
        web_search_default: bool = False,
        x_search_default: bool = False,
        web_fetch_default: bool = False,
        service_tier_supported: bool = False,
        service_tier_default: str | None = None,
        available_service_tiers: tuple[str, ...] | None = None,
        task_budget_supported: bool = False,
        task_budget_default: int | None = None,
        sampling_overrides: dict[str, float | int] | None = None,
        provider: Provider = Provider.RESPONSES,
        selected_model_name: str | None = None,
        model_info_override: ModelInfo | None = None,
        overlay_name: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.provider = provider
        self._model_info_override = model_info_override
        model_params = resolve_base_model_params(provider=provider, model_name=model_name)
        if model_info_override is not None:
            model_params = ModelParameters(
                context_window=model_info_override.context_window or 0,
                max_output_tokens=model_info_override.max_output_tokens or 0,
                tokenizes=model_info_override.tokenizes,
                json_mode=model_info_override.json_mode,
                reasoning=model_info_override.reasoning,
                default_provider=provider,
            )
        self.resolved_model = ResolvedModelSpec(
            raw_input=selected_model_name or model_name,
            selected_model_name=selected_model_name or model_name,
            source="overlay" if overlay_name is not None else "direct",
            model_config=ModelConfig(provider=provider, model_name=model_name),
            provider=provider,
            wire_model_name=model_name,
            overlay=(
                _build_overlay(overlay_name, provider=provider, model_name=model_name)
                if overlay_name is not None
                else None
            ),
            model_params=model_params,
        )
        self.default_request_params = RequestParams()
        if sampling_overrides:
            self.default_request_params = self.default_request_params.model_copy(
                update=sampling_overrides
            )
        self.reasoning_effort_spec: ReasoningEffortSpec | None = ReasoningEffortSpec(
            kind="effort",
            allowed_efforts=["low", "medium", "high", "max"],
            allow_auto=True,
            default=ReasoningEffortSetting(kind="effort", value="auto"),
        )
        self.reasoning_effort = None
        self.text_verbosity_spec: TextVerbositySpec | None = TextVerbositySpec()
        self.text_verbosity = None
        self.configured_transport = "sse"
        self.active_transport = None
        self.service_tier_supported = service_tier_supported
        if available_service_tiers is None and service_tier_supported:
            available_service_tiers = ("fast", "flex")
        self.available_service_tiers = available_service_tiers or ()
        self._service_tier = service_tier_default
        self.task_budget_supported = task_budget_supported
        self._task_budget_tokens = task_budget_default
        self.web_search_supported = web_search_supported
        self.x_search_supported = x_search_supported
        self.web_fetch_supported = web_fetch_supported
        self._web_search_default = web_search_default
        self._x_search_default = x_search_default
        self._web_fetch_default = web_fetch_default
        self._web_search_override: bool | None = None
        self._x_search_override: bool | None = None
        self._web_fetch_override: bool | None = None

    @property
    def web_tools_enabled(self) -> tuple[bool, bool]:
        search = (
            self._web_search_override
            if self._web_search_override is not None
            else self._web_search_default
        )
        fetch = (
            self._web_fetch_override
            if self._web_fetch_override is not None
            else self._web_fetch_default
        )
        return bool(search), bool(fetch)

    @property
    def web_search_enabled(self) -> bool:
        search_enabled, _ = self.web_tools_enabled
        return search_enabled

    @property
    def web_fetch_enabled(self) -> bool:
        _, fetch_enabled = self.web_tools_enabled
        return fetch_enabled

    @property
    def x_search_enabled(self) -> bool:
        return bool(
            self._x_search_override
            if self._x_search_override is not None
            else self._x_search_default
        )

    @property
    def service_tier(self) -> str | None:
        return self._service_tier

    @property
    def task_budget_tokens(self) -> int | None:
        return self._task_budget_tokens

    @property
    def model_info(self) -> ModelInfo | None:
        if self._model_info_override is not None:
            return self._model_info_override
        return ModelInfo.from_name(self.model_name, self.provider)

    def set_web_search_enabled(self, value: bool | None) -> None:
        if value is not None and not self.web_search_supported:
            raise ValueError("Current model does not support web search configuration.")
        self._web_search_override = value

    def set_x_search_enabled(self, value: bool | None) -> None:
        if value is not None and not self.x_search_supported:
            raise ValueError("Current model does not support X Search configuration.")
        self._x_search_override = value

    def set_web_fetch_enabled(self, value: bool | None) -> None:
        if value is not None and not self.web_fetch_supported:
            raise ValueError("Current model does not support web fetch configuration.")
        self._web_fetch_override = value

    def set_service_tier(self, value: str | None) -> None:
        if value is not None and not self.service_tier_supported:
            raise ValueError("Current model does not support service tier configuration.")
        if value is not None and value not in self.available_service_tiers:
            allowed = ", ".join(self.available_service_tiers) or "standard"
            raise ValueError(
                f"Current model supports only {allowed} or unset (standard) service tier."
            )
        self._service_tier = value

    def set_task_budget_tokens(self, value: int | None) -> None:
        if value is not None and not self.task_budget_supported:
            raise ValueError("Current model does not support task budget configuration.")
        self._task_budget_tokens = value


class _StubShellRuntime:
    def __init__(self, output_byte_limit: int) -> None:
        self.output_byte_limit = output_byte_limit


class _StubAgent:
    def __init__(
        self,
        llm: _StubLLM,
        shell_limit: int | None = None,
        *,
        set_model_error: Exception | None = None,
        before_set_model: Callable[[], None] | None = None,
    ) -> None:
        self.llm = llm
        self._llm = llm
        self.shell_runtime = _StubShellRuntime(shell_limit) if shell_limit is not None else None
        self.config = SimpleNamespace(model=llm.model_name)
        self._set_model_error = set_model_error
        self._before_set_model = before_set_model

    async def set_model(self, model: str | None) -> None:
        if self._before_set_model is not None:
            self._before_set_model()
        if self._set_model_error is not None:
            raise self._set_model_error
        self.config.model = model
        if model is not None:
            self.llm.model_name = model
            self._llm.model_name = model
            self.llm.resolved_model = ResolvedModelSpec(
                raw_input=model,
                selected_model_name=model,
                source="direct",
                model_config=ModelConfig(provider=self.llm.provider, model_name=model),
                provider=self.llm.provider,
                wire_model_name=model,
            )
            self._llm.resolved_model = self.llm.resolved_model

    def clear(self, *, clear_prompts: bool = False) -> None:
        del clear_prompts


class _StubAgentProvider:
    def __init__(self, agent: _StubAgent | LlmAgent) -> None:
        self._instance = agent

    def _agent(self, name: str) -> _StubAgent | LlmAgent:
        return self._instance

    def visible_agent_names(self, *, force_include: str | None = None):
        del force_include
        return ["test"]

    def registered_agent_names(self):
        return ["test"]

    def registered_agents(self):
        return {"test": self._instance}

    def resolve_target_agent_name(self, agent_name: str | None = None):
        return agent_name or "test"

    async def list_prompts(self, namespace: str | None, agent_name: str | None = None):
        return {}


def _ctx(
    agent_or_llm: _StubLLM | _StubAgent | LlmAgent,
    *,
    shell_limit: int | None = None,
    settings: Settings | None = None,
    io: _StubIO | None = None,
) -> CommandContext:
    agent = (
        _StubAgent(agent_or_llm, shell_limit=shell_limit)
        if isinstance(agent_or_llm, _StubLLM)
        else agent_or_llm
    )
    return CommandContext(
        agent_provider=_StubAgentProvider(agent),
        current_agent_name="test",
        io=io or _StubIO(),
        settings=settings or Settings(),
    )


def _texts(outcome: CommandOutcome) -> list[str]:
    return [str(m.text) for m in outcome.messages]


def _detail_rows(outcome: CommandOutcome) -> dict[str, str]:
    rows: dict[str, str] = {}
    if not outcome.messages:
        return rows
    for line in str(outcome.messages[0].text).splitlines():
        if not line.strip():
            continue
        label, value = line.split("  ", maxsplit=1)
        rows[label.strip()] = value.strip()
    return rows


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "window", "lite"),
    [
        ("sol", "500,000 tokens", "off (enable with ?lite=on)"),
        ("sol?long_context=true&lite=on", "872,000 tokens", "on"),
        ("responses.gpt-6.2-astra?context=1m", "1,050,000 tokens", None),
    ],
)
async def test_model_status_shows_effective_window_and_lite_mode(
    model: str, window: str, lite: str | None
) -> None:
    settings = Settings()
    agent = LlmAgent(AgentConfig(name="test"), context=Context(config=settings))
    await agent.attach_llm(ModelFactory.create_factory(model))

    rows = _detail_rows(
        await handle_model_status(_ctx(agent, settings=settings), agent_name="test")
    )

    assert rows["Context window"] == window
    assert rows.get("Responses Lite") == lite


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "compaction_settings", "expected"),
    [
        ("sol", CompactionSettings(), "provider-native (on-demand); auto at 85% of context"),
        (
            "sol?compaction=client",
            CompactionSettings(),
            "client (fast-agent summary); auto at 85% of context",
        ),
        (
            "sol",
            CompactionSettings(strategy="client"),
            "client (fast-agent summary); auto at 85% of context",
        ),
        (
            "sol",
            CompactionSettings(prompt="Keep the migration details."),
            "client (fast-agent summary); auto at 85% of context",
        ),
        (
            "sol",
            CompactionSettings(auto=False),
            "provider-native (on-demand); auto-compaction off",
        ),
        (
            "copilot.claude-opus-5.5",
            CompactionSettings(),
            "provider-native (in-request); auto at 85% of context (850,000 tokens)",
        ),
        (
            "copilot.claude-sonnet-5.5",
            CompactionSettings(),
            "provider-native (in-request); auto at 85% of context (850,000 tokens)",
        ),
        (
            "copilot.claude-haiku-5.5?compact_at=40k",
            CompactionSettings(),
            "provider-native (in-request); auto at 50,000 tokens (5% of context)",
        ),
        (
            "copilot.claude-sonnet-5.5?compaction=client",
            CompactionSettings(),
            "client (fast-agent summary); auto at 85% of context",
        ),
        (
            "copilot.claude-sonnet-5.5",
            CompactionSettings(strategy="client"),
            "client (fast-agent summary); auto at 85% of context",
        ),
        (
            "copilot.claude-sonnet-5.5",
            CompactionSettings(prompt="Keep the migration details."),
            "client (fast-agent summary); auto at 85% of context",
        ),
        (
            "copilot.claude-sonnet-5.5",
            CompactionSettings(auto=False),
            "client (fast-agent summary); auto-compaction off",
        ),
        (
            "anthropic.claude-sonnet-5-5",
            CompactionSettings(),
            "client (fast-agent summary); auto at 85% of context",
        ),
        # Grok 4.7 compacts below its 200k long-context price tier unless config overrides.
        (
            "xai.grok-4.7",
            CompactionSettings(),
            "provider-native (on-demand); auto at 190,000 tokens (38% of context)",
        ),
        (
            "xai.grok-4.7",
            CompactionSettings(threshold=0.6),
            "provider-native (on-demand); auto at 60% of context (300,000 tokens)",
        ),
        # The model string wins over config.
        (
            "xai.grok-4.7?compact_at=150k",
            CompactionSettings(threshold=0.6),
            "provider-native (on-demand); auto at 150,000 tokens (30% of context)",
        ),
    ],
)
async def test_model_status_shows_effective_compaction(
    model: str, compaction_settings: CompactionSettings, expected: str
) -> None:
    settings = Settings(compaction=compaction_settings)
    agent = LlmAgent(AgentConfig(name="test"), context=Context(config=settings))
    await agent.attach_llm(ModelFactory.create_factory(model))
    ctx = _ctx(agent, settings=settings)

    outcome = await handle_model_status(ctx, agent_name="test")

    assert len(outcome.messages) == 1
    assert _detail_rows(outcome)["Compaction"].startswith(expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ("none", "off"))
@pytest.mark.parametrize(
    "model, expected",
    [
        ("inkling", ReasoningEffortSetting(kind="effort", value="minimal")),
        ("hf.Qwen/Qwen3.8-27B", ReasoningEffortSetting(kind="toggle", value=False)),
    ],
)
async def test_model_reasoning_hf_disable_reports_effective_setting(
    value: str, model: str, expected: ReasoningEffortSetting
) -> None:
    settings = Settings()
    agent = LlmAgent(AgentConfig(name="test"), context=Context(config=settings))
    await agent.attach_llm(ModelFactory.create_factory(model))
    ctx = _ctx(agent, settings=settings)

    outcome = await handle_model_reasoning(ctx, agent_name="test", value=value)

    assert agent.llm is not None
    assert agent.llm.reasoning_effort == expected
    label = "disabled" if expected.kind == "toggle" else "effort=minimal"
    assert any(label in str(message.text) for message in outcome.messages)
    assert all(message.channel != "error" for message in outcome.messages)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("alias", "billing", "budget"),
    [("astra", "Codex subscription", "rolling 24h"), ("gpt63astra", "OpenAI API", "24h deadline")],
)
async def test_model_reasoning_astra_shows_guidance_only_when_enabling_persistent(
    alias: str, billing: str, budget: str
) -> None:
    settings = Settings()
    agent = LlmAgent(AgentConfig(name="test"), context=Context(config=settings))
    await agent.attach_llm(ModelFactory.create_factory(alias))
    ctx = _ctx(agent, settings=settings)

    enabled = await handle_model_reasoning(ctx, agent_name="test", value="persistent")

    assert agent.llm is not None
    assert agent.llm.reasoning_effort is not None
    assert agent.llm.reasoning_effort.value == "persistent"
    text = "\n".join(str(message.text) for message in enabled.messages)
    assert "persistent" in text
    assert billing in text and "24-hour" in text
    assert "more tokens" in text
    assert "message to steer" in text
    assert "/stop" in text
    assert "/model reasoning high" in text

    status = await handle_model_reasoning(ctx, agent_name="test", value=None)
    assert any(
        budget in str(message.text) and billing in str(message.text) for message in status.messages
    )

    disabled = await handle_model_reasoning(ctx, agent_name="test", value="high")

    assert agent.llm.reasoning_effort is not None
    assert agent.llm.reasoning_effort.value == "high"
    text = "\n".join(str(message.text) for message in disabled.messages)
    assert "effort=high" in text
    assert billing not in text


@pytest.mark.asyncio
@pytest.mark.parametrize("save_next_turn", [False, True])
async def test_model_reasoning_restores_explicit_default_over_persistent_config(
    tmp_path: Path, save_next_turn: bool
) -> None:
    settings = Settings.model_validate({"responses": {"reasoning": "persistent"}})
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / ".fast-agent", respect_env_override=False
    )
    session = manager.create_session()
    agent = LlmAgent(AgentConfig("test"), context=Context(config=settings))
    try:
        llm = await agent.attach_llm(ModelFactory.create_factory("responses.gpt-6.3-astra"))
        assert llm.reasoning_effort == ReasoningEffortSetting(kind="effort", value="persistent")
        agent.load_message_history([Prompt.user("first question")])
        await session.save_history(agent)
        ctx = CommandContext(
            agent_provider=_StubAgentProvider(agent),
            current_agent_name="test",
            io=_StubIO(),
            settings=settings,
            session_manager=manager,
        )
        await handle_model_reasoning(ctx, agent_name="test", value="medium")
        if save_next_turn:
            await session.save_history(agent)
        manager.release_session(session)
        resumed = manager.load_session(session.session_id)
        assert resumed is not None
        saved = resumed.snapshot.continuation.agents["test"]
        assert saved.model_spec is not None
        await agent.set_model(saved.model_spec)
        assert agent.llm is not None
        assert agent.llm.reasoning_effort == ReasoningEffortSetting(kind="effort", value="medium")
    finally:
        await agent.shutdown()
        manager.close()


@pytest.mark.asyncio
async def test_model_reasoning_includes_shell_budget_details() -> None:
    llm = _StubLLM("claude-opus-4-6")
    ctx = _ctx(llm, shell_limit=21120)

    outcome = await handle_model_reasoning(ctx, agent_name="test", value=None)
    assert len(outcome.messages) == 1
    rows = _detail_rows(outcome)

    assert rows["Provider"] == "responses"
    assert rows["Selected model"] == "claude-opus-4-6"
    assert "Display model" not in rows
    assert "Wire model" not in rows
    assert rows["Max output"] == "128,000 tokens"
    assert rows["Shell budget"] == "21,120 bytes (~6.4k tokens, active runtime)"


@pytest.mark.asyncio
async def test_model_reasoning_is_overlay_aware_for_context_and_output_limits() -> None:
    llm = _StubLLM(
        "claude-haiku-4-5",
        provider=Provider.ANTHROPIC,
        selected_model_name="haikutiny",
        overlay_name="haikutiny",
        model_info_override=ModelInfo(
            name="claude-haiku-4-5",
            provider=Provider.ANTHROPIC,
            context_window=8192,
            max_output_tokens=1024,
            tokenizes=["text/plain"],
            json_mode=None,
            reasoning=None,
        ),
    )
    ctx = _ctx(llm)

    outcome = await handle_model_reasoning(ctx, agent_name="test", value=None)
    rows = _detail_rows(outcome)

    assert rows["Provider"] == "anthropic"
    assert rows["Selected model"] == "haikutiny"
    assert "Display model" not in rows
    assert rows["Wire model"] == "claude-haiku-4-5"
    assert rows["Context window"] == "8,192 tokens"
    assert rows["Max output"] == "1,024 tokens"


@pytest.mark.asyncio
async def test_model_reasoning_includes_config_override_budget_when_runtime_missing() -> None:
    llm = _StubLLM("claude-opus-4-6")
    provider = _StubAgentProvider(_StubAgent(llm, shell_limit=None))
    ctx = CommandContext(
        agent_provider=provider,
        current_agent_name="test",
        io=_StubIO(),
        settings=Settings(shell_execution=ShellSettings(output_byte_limit=9000)),
    )

    outcome = await handle_model_reasoning(ctx, agent_name="test", value=None)
    rows = _detail_rows(outcome)

    assert rows["Shell budget"] == "9,000 bytes (~2.7k tokens, config override)"


@pytest.mark.asyncio
async def test_model_reasoning_includes_transport_details_for_configurable_models() -> None:
    llm = _StubLLM("gpt-5.3-codex")
    llm.configured_transport = "websocket"
    llm.active_transport = "sse"
    ctx = _ctx(llm)

    outcome = await handle_model_reasoning(ctx, agent_name="test", value=None)
    rows = _detail_rows(outcome)

    assert (
        rows["Transport"]
        == "sse  (websocket fallback; configured: websocket; available: sse, websocket)"
    )


@pytest.mark.asyncio
async def test_model_reasoning_includes_runtime_setting_details_when_available() -> None:
    llm = _StubLLM(
        "gpt-5.4",
        web_search_supported=True,
        web_search_default=True,
        web_fetch_supported=True,
        web_fetch_default=False,
        service_tier_supported=True,
        service_tier_default="flex",
    )
    ctx = _ctx(llm)

    outcome = await handle_model_reasoning(ctx, agent_name="test", value=None)
    rows = _detail_rows(outcome)

    assert rows["Text verbosity"] == "medium"
    assert rows["Service tier"] == "flex"
    assert rows["Web search"] == "enabled"
    assert rows["Web fetch"] == "disabled"


@pytest.mark.asyncio
async def test_model_status_emits_single_message_without_reasoning_warning_when_unsupported() -> (
    None
):
    llm = _StubLLM("gpt-4.1")
    llm.reasoning_effort_spec = None
    ctx = _ctx(llm)

    outcome = await handle_model_status(ctx, agent_name="test")
    assert len(outcome.messages) == 1
    rows = _detail_rows(outcome)
    assert rows["Provider"] == "responses"
    assert rows["Selected model"] == "gpt-4.1"
    assert "Reasoning" not in rows


@pytest.mark.asyncio
async def test_model_reasoning_shows_model_details_when_reasoning_unsupported() -> None:
    llm = _StubLLM("gpt-4.1")
    llm.reasoning_effort_spec = None
    ctx = _ctx(llm)

    outcome = await handle_model_reasoning(ctx, agent_name="test", value=None)
    rows = _detail_rows(outcome)
    text_messages = _texts(outcome)

    assert rows["Provider"] == "responses"
    assert rows["Selected model"] == "gpt-4.1"
    assert "Current model does not support reasoning effort configuration." in text_messages


@pytest.mark.asyncio
async def test_model_reasoning_displays_sampling_overrides() -> None:
    llm = _StubLLM(
        "Qwen/Qwen3.5-397B-A17B",
        sampling_overrides={
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
        },
    )
    ctx = _ctx(llm)

    outcome = await handle_model_reasoning(ctx, agent_name="test", value=None)
    rows = _detail_rows(outcome)

    assert rows["Sampling"] == (
        "temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, "
        "presence_penalty=0.0, repetition_penalty=1.0"
    )


@pytest.mark.asyncio
async def test_model_reasoning_rounds_noisy_sampling_override_floats() -> None:
    llm = _StubLLM(
        "unsloth/Qwen3.5-9B-GGUF",
        sampling_overrides={
            "temperature": 0.800000011920929,
            "top_p": 0.949999988079071,
            "top_k": 40,
            "min_p": 0.05000000074505806,
        },
    )
    ctx = _ctx(llm)

    outcome = await handle_model_reasoning(ctx, agent_name="test", value=None)
    rows = _detail_rows(outcome)

    assert rows["Sampling"] == "temperature=0.8, top_p=0.95, top_k=40, min_p=0.05"


@pytest.mark.asyncio
async def test_model_verbosity_shows_model_details_when_unsupported() -> None:
    llm = _StubLLM("o1")
    llm.text_verbosity_spec = None
    ctx = _ctx(llm)

    outcome = await handle_model_verbosity(ctx, agent_name="test", value=None)
    rows = _detail_rows(outcome)
    text_messages = _texts(outcome)

    assert rows["Provider"] == "responses"
    assert rows["Selected model"] == "o1"
    assert "Current model does not support text verbosity configuration." in text_messages


@pytest.mark.asyncio
async def test_model_web_search_reports_when_unsupported() -> None:
    llm = _StubLLM("gpt-4.1", web_search_supported=False)
    ctx = _ctx(llm)

    outcome = await handle_model_web_search(ctx, agent_name="test", value=None)
    text_messages = _texts(outcome)

    assert "Current model does not support web_search configuration." in text_messages


@pytest.mark.asyncio
async def test_model_web_search_set_and_reset_to_default() -> None:
    llm = _StubLLM(
        "gpt-5",
        web_search_supported=True,
        web_search_default=False,
    )
    ctx = _ctx(llm)

    set_outcome = await handle_model_web_search(ctx, agent_name="test", value="on")
    set_text = _texts(set_outcome)
    assert "Web search: set to enabled." in set_text

    reset_outcome = await handle_model_web_search(ctx, agent_name="test", value="default")
    reset_text = _texts(reset_outcome)
    assert "Web search: set to default (disabled)." in reset_text


@pytest.mark.asyncio
async def test_model_x_search_set_and_reset_to_default() -> None:
    llm = _StubLLM(
        "grok-4.3",
        provider=Provider.XAI,
        x_search_supported=True,
        x_search_default=False,
    )
    ctx = _ctx(llm)

    set_outcome = await handle_model_x_search(ctx, agent_name="test", value="on")
    set_text = _texts(set_outcome)
    assert "X Search: set to enabled." in set_text

    reset_outcome = await handle_model_x_search(ctx, agent_name="test", value="default")
    reset_text = _texts(reset_outcome)
    assert "X Search: set to default (disabled)." in reset_text


@pytest.mark.asyncio
async def test_model_fast_reports_when_unsupported() -> None:
    llm = _StubLLM("gpt-4.1", service_tier_supported=False)
    ctx = _ctx(llm)

    outcome = await handle_model_fast(ctx, agent_name="test", value="status")
    text_messages = _texts(outcome)

    assert "Current model does not support service tier configuration." in text_messages


@pytest.mark.asyncio
async def test_model_fast_toggle_and_status() -> None:
    llm = _StubLLM("gpt-5", service_tier_supported=True)
    ctx = _ctx(llm)

    toggle_outcome = await handle_model_fast(ctx, agent_name="test", value=None)
    toggle_text = _texts(toggle_outcome)
    assert "Service tier: set to fast." in toggle_text

    status_outcome = await handle_model_fast(ctx, agent_name="test", value="status")
    status_text = _texts(status_outcome)
    assert "Service tier: fast. Allowed values: on, off, flex, status." in status_text

    off_outcome = await handle_model_fast(ctx, agent_name="test", value="off")
    off_text = _texts(off_outcome)
    assert "Service tier: set to default." in off_text

    flex_outcome = await handle_model_fast(ctx, agent_name="test", value="flex")
    flex_text = _texts(flex_outcome)
    assert "Service tier: set to flex." in flex_text


@pytest.mark.asyncio
async def test_model_fast_codexresponses_omits_flex_value() -> None:
    llm = _StubLLM(
        "gpt-5.4",
        service_tier_supported=True,
        available_service_tiers=("fast",),
    )
    llm.provider = Provider.CODEX_RESPONSES
    ctx = _ctx(llm)

    status_outcome = await handle_model_fast(ctx, agent_name="test", value="status")
    status_text = _texts(status_outcome)
    assert "Service tier: default. Allowed values: on, off, status." in status_text

    flex_outcome = await handle_model_fast(ctx, agent_name="test", value="flex")
    flex_text = _texts(flex_outcome)
    assert "Invalid service tier value 'flex'. Allowed values: on, off, status." in flex_text


@pytest.mark.asyncio
async def test_model_fast_flex_only_model_uses_flex_for_toggle() -> None:
    llm = _StubLLM(
        "gemini-3.7-flash",
        service_tier_supported=True,
        available_service_tiers=("flex",),
    )
    llm.provider = Provider.GOOGLE
    ctx = _ctx(llm)

    toggle_outcome = await handle_model_fast(ctx, agent_name="test", value=None)
    toggle_text = _texts(toggle_outcome)
    assert "Service tier: set to flex." in toggle_text

    status_outcome = await handle_model_fast(ctx, agent_name="test", value="status")
    status_text = _texts(status_outcome)
    assert "Service tier: flex. Allowed values: off, flex, status." in status_text

    on_outcome = await handle_model_fast(ctx, agent_name="test", value="on")
    on_text = _texts(on_outcome)
    assert "Invalid service tier value 'on'. Allowed values: off, flex, status." in on_text


@pytest.mark.asyncio
async def test_model_fast_rejects_invalid_value() -> None:
    llm = _StubLLM("gpt-5", service_tier_supported=True)
    ctx = _ctx(llm)

    outcome = await handle_model_fast(ctx, agent_name="test", value="maybe")
    text_messages = _texts(outcome)

    assert (
        "Invalid service tier value 'maybe'. Allowed values: on, off, flex, status."
        in text_messages
    )


@pytest.mark.asyncio
async def test_model_web_fetch_set_when_supported() -> None:
    llm = _StubLLM(
        "claude-sonnet-4-6",
        web_fetch_supported=True,
        web_fetch_default=False,
    )
    ctx = _ctx(llm)

    outcome = await handle_model_web_fetch(ctx, agent_name="test", value="on")
    text_messages = _texts(outcome)

    assert "Web fetch: set to enabled." in text_messages


@pytest.mark.asyncio
async def test_model_web_search_rejects_invalid_value() -> None:
    llm = _StubLLM("gpt-5", web_search_supported=True)
    ctx = _ctx(llm)

    outcome = await handle_model_web_search(ctx, agent_name="test", value="maybe")
    text_messages = _texts(outcome)

    assert "Invalid web_search value 'maybe'. Allowed values: on, off, default." in text_messages


@pytest.mark.asyncio
async def test_model_switch_validates_before_session_boundary(tmp_path: Path) -> None:
    manager = SessionManager(cwd=tmp_path, home_override=tmp_path / ".fast-agent")
    old_session = manager.create_session()
    manager.set_current_session(old_session)
    phases: list[tuple[str, bool]] = []

    class ObservedAgent(LlmAgent):
        def _validate_llm_attachment(
            self, llm: FastAgentLLMProtocol, *, for_new_session: bool = False
        ) -> None:
            super()._validate_llm_attachment(llm, for_new_session=for_new_session)
            phases.append(("validate", manager.current_session is old_session))

        def _on_llm_attached(self, llm: FastAgentLLMProtocol) -> None:
            super()._on_llm_attached(llm)
            phases.append(("activate", manager.current_session is old_session))

    source = "passthrough"
    target = "playback"
    agent = ObservedAgent(AgentConfig("test", model=source))
    await agent.attach_llm(ModelFactory.create_factory(source))
    phases.clear()
    agent.load_message_history([Prompt.user("old conversation")])
    ctx = CommandContext(
        agent_provider=_StubAgentProvider(agent),
        current_agent_name="test",
        io=_StubIO(),
        session_manager=manager,
    )
    try:
        outcome = await handle_model_switch(ctx, agent_name="test", value=target)
        assert phases == [("validate", True), ("activate", False)]
        assert agent.config.model == target
        assert not agent.message_history
        assert manager.current_session is not old_session
        assert any(str(m.text).startswith("Created session: ") for m in outcome.messages)
        assert all(m.channel != "error" for m in outcome.messages)
    finally:
        await agent.shutdown()
        manager.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("target", "error"),
    [
        ("$system.typo", "could not be resolved"),
        ("codexresponses.gpt-6.2-astra?max_tokens=4096", "does not support max_tokens"),
        ("anthropic.claude-sonnet-4-6", "Provider-managed connectors"),
        ("responses.gpt-6.2-astra?ptc=on", "PTC currently supports local POSIX"),
    ],
)
async def test_model_switch_rejection_keeps_existing_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str, error: str
) -> None:
    manager = SessionManager(cwd=tmp_path, home_override=tmp_path / ".fast-agent")
    old_session = manager.create_session()
    manager.set_current_session(old_session)

    source = "responses.gpt-6.2-astra?ptc=off"
    agent = McpAgent(
        AgentConfig("test", model=source, api_key="dummy-source-key", servers=[], skills=[]),
        context=Context(config=Settings(), server_registry=ServerRegistry()),
    )
    monkeypatch.setattr(agent, "_ptc_environment_supported", lambda: False)
    agent._provider_managed_mcp_state = ProviderManagedMCPState(
        attachments=(
            ProviderManagedMCPAttachment(
                server_name="connector", server_description=None, connector_id="connector_gmail"
            ),
        )
    )
    old_llm = await agent.attach_llm(
        ModelFactory.create_factory(source),
        api_key="dummy-source-key",
        request_params=RequestParams(max_iterations=7),
    )
    agent.restore_ptc(False)
    agent.load_message_history([Prompt.user("keep this")])
    ctx = CommandContext(
        agent_provider=_StubAgentProvider(agent),
        current_agent_name="test",
        io=_StubIO(),
        session_manager=manager,
    )
    try:
        outcome = await handle_model_switch(ctx, agent_name="test", value=target)
        assert any(m.channel == "error" and error in str(m.text) for m in outcome.messages)
        assert manager.current_session is old_session
        assert agent.llm is old_llm
        assert agent.config.model == source
        assert agent.config.api_key == "dummy-source-key"
        assert not agent.ptc_enabled
        assert [m.last_text() for m in agent.message_history] == ["keep this"]
        clone = await agent.spawn_isolated_instance()
        try:
            assert clone.llm is not None
            assert clone.provider is Provider.RESPONSES
            assert clone.llm.get_request_params().max_iterations == 7
        finally:
            await clone.shutdown()
    finally:
        await agent.shutdown()
        manager.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("saved_ptc", [True, False])
async def test_model_switch_discards_resumed_ptc_setting(saved_ptc: bool) -> None:
    agent = McpAgent(
        AgentConfig("test", model="passthrough", servers=[], skills=[]),
        context=Context(config=Settings()),
    )
    ctx = CommandContext(
        agent_provider=_StubAgentProvider(agent),
        current_agent_name="test",
        io=_StubIO(),
        settings=Settings(),
        no_home=True,
    )
    try:
        agent.restore_ptc(saved_ptc)
        await agent.attach_llm(ModelFactory.create_factory("passthrough"))
        agent.set_external_runtime(None)
        assert agent.ptc_enabled is saved_ptc

        model = f"passthrough?ptc={'off' if saved_ptc else 'on'}"
        await handle_model_switch(ctx, agent_name="test", value=model)

        assert agent.config.model == model
        tools = {tool.name for tool in (await agent.list_tools()).tools}
        assert (PTC_TOOL_NAME in tools) is (not saved_ptc)
        assert (PTC_BATCHING_INSTRUCTION in agent.instruction) is (not saved_ptc)
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_new_session_refreshes_prompt_after_resumed_ptc(tmp_path: Path) -> None:
    agent = McpAgent(AgentConfig("test", skills=[]), context=Context(config=Settings()))
    ctx = CommandContext(
        agent_provider=_StubAgentProvider(agent),
        current_agent_name="test",
        io=_StubIO(),
        settings=Settings(home=str(tmp_path)),
    )
    try:
        agent.restore_ptc(True)
        await agent.attach_llm(ModelFactory.create_factory("passthrough?ptc=off"))
        assert PTC_BATCHING_INSTRUCTION in agent.instruction
        await apply_session_new_history_reset(ctx, CommandOutcome())
        assert PTC_BATCHING_INSTRUCTION not in agent.instruction
        assert PTC_TOOL_NAME not in {tool.name for tool in (await agent.list_tools()).tools}
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_model_switch_uses_selector_when_value_missing() -> None:
    llm = _StubLLM("claude-haiku-4-5")
    agent = _StubAgent(llm)
    provider = _StubAgentProvider(agent)
    ctx = CommandContext(
        agent_provider=provider,
        current_agent_name="test",
        io=_StubIO(model_selection_response="gpt-5-mini"),
        settings=Settings(),
        no_home=True,
    )

    await handle_model_switch(ctx, agent_name="test", value=None)

    assert agent.config.model == "gpt-5-mini"
    assert llm.model_name == "gpt-5-mini"


@pytest.mark.asyncio
async def test_model_switch_reopens_overlay_selection_on_overlay_provider() -> None:
    llm = _StubLLM(
        "claude-haiku-4-5",
        provider=Provider.ANTHROPIC,
        selected_model_name="haikutiny",
        overlay_name="haikutiny",
    )
    agent = _StubAgent(llm)
    provider = _StubAgentProvider(agent)
    io = _StubIO(model_selection_response="haikutiny")
    ctx = CommandContext(
        agent_provider=provider,
        current_agent_name="test",
        io=io,
        settings=Settings(),
    )

    outcome = await handle_model_switch(ctx, agent_name="test", value=None)

    assert io.last_initial_provider == "overlays"
    assert io.last_default_model == "haikutiny"
    assert any("already active" in str(message.text) for message in outcome.messages)


@pytest.mark.asyncio
async def test_model_switch_reopens_vertex_selection_for_anthropic_vertex_model() -> None:
    llm = _StubLLM(
        "claude-sonnet-4-6",
        provider=Provider.ANTHROPIC_VERTEX,
        selected_model_name="anthropic-vertex.claude-sonnet-4-6",
    )
    agent = _StubAgent(llm)
    provider = _StubAgentProvider(agent)
    io = _StubIO(model_selection_response="anthropic-vertex.claude-sonnet-4-6")
    ctx = CommandContext(
        agent_provider=provider,
        current_agent_name="test",
        io=io,
        settings=Settings(),
    )

    outcome = await handle_model_switch(ctx, agent_name="test", value=None)

    assert io.last_initial_provider == Provider.ANTHROPIC_VERTEX.config_name
    assert io.last_default_model == "anthropic-vertex.claude-sonnet-4-6"
    assert any("already active" in str(message.text) for message in outcome.messages)


@pytest.mark.asyncio
async def test_model_switch_does_not_start_session_when_model_is_already_active(
    tmp_path: Path,
) -> None:
    llm = _StubLLM("gpt-5-mini")
    agent = _StubAgent(llm)
    provider = _StubAgentProvider(agent)
    ctx = CommandContext(
        agent_provider=provider,
        current_agent_name="test",
        io=_StubIO(),
        settings=Settings(home=str(tmp_path / "fast-agent")),
        session_manager=SessionManager(home_override=tmp_path / "fast-agent"),
    )

    outcome = await handle_model_switch(ctx, agent_name="test", value="gpt-5-mini")

    assert ctx.resolve_session_manager().current_session is None
    assert any("already active" in str(message.text) for message in outcome.messages)


@pytest.mark.asyncio
async def test_model_switch_returns_model_config_errors_without_raising() -> None:
    llm = _StubLLM("claude-haiku-4-5")
    agent = _StubAgent(
        llm,
        set_model_error=ModelConfigError(
            "Model reference '$system.typo' could not be resolved",
            "Available references: $system.default",
        ),
    )
    provider = _StubAgentProvider(agent)
    ctx = CommandContext(
        agent_provider=provider,
        current_agent_name="test",
        io=_StubIO(),
        settings=Settings(),
        no_home=True,
    )

    outcome = await handle_model_switch(ctx, agent_name="test", value="$system.typo")
    text_messages = [str(message.text) for message in outcome.messages]

    assert (
        "Model reference '$system.typo' could not be resolved: Available references: $system.default"
        in text_messages
    )


@pytest.mark.asyncio
async def test_model_task_budget_reports_current_value_when_supported() -> None:
    llm = _StubLLM(
        "claude-opus-4-7",
        provider=Provider.ANTHROPIC,
        task_budget_supported=True,
        task_budget_default=128_000,
    )
    agent = _StubAgent(llm)
    provider = _StubAgentProvider(agent)
    ctx = CommandContext(
        agent_provider=provider,
        current_agent_name="test",
        io=_StubIO(),
        settings=Settings(),
    )

    outcome = await handle_model_task_budget(ctx, agent_name="test", value=None)

    rendered = [str(message.text) for message in outcome.messages]
    assert any("Task budget: 128k." in line for line in rendered)


@pytest.mark.asyncio
async def test_model_task_budget_set_when_supported() -> None:
    llm = _StubLLM(
        "claude-opus-4-7",
        provider=Provider.ANTHROPIC,
        task_budget_supported=True,
    )
    agent = _StubAgent(llm)
    provider = _StubAgentProvider(agent)
    ctx = CommandContext(
        agent_provider=provider,
        current_agent_name="test",
        io=_StubIO(),
        settings=Settings(),
    )

    outcome = await handle_model_task_budget(ctx, agent_name="test", value="64k")

    assert llm.task_budget_tokens == 64_000
    assert any(
        str(message.text) == f"Task budget: set to {format_task_budget_tokens(64_000)}."
        for message in outcome.messages
    )


@pytest.mark.asyncio
async def test_model_task_budget_rejects_values_below_minimum() -> None:
    llm = _StubLLM(
        "claude-opus-4-7",
        provider=Provider.ANTHROPIC,
        task_budget_supported=True,
    )
    agent = _StubAgent(llm)
    provider = _StubAgentProvider(agent)
    ctx = CommandContext(
        agent_provider=provider,
        current_agent_name="test",
        io=_StubIO(),
        settings=Settings(),
    )

    outcome = await handle_model_task_budget(ctx, agent_name="test", value="10k")

    assert llm.task_budget_tokens is None
    assert any(
        "Task budget must be at least 20,000 tokens." in str(message.text)
        for message in outcome.messages
    )
