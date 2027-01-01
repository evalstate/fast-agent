"""Root Settings model and top-level feature section models."""

import re
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator
from pydantic.fields import FieldInfo
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

from fast_agent.command_actions import PluginCommandActionSpec, parse_plugin_command_action_specs
from fast_agent.plugins.models import (
    PluginPostUserTurnSpec,
    PluginToolCallReviewSpec,
    PluginToolSpec,
)
from fast_agent.tools.environment_config import EnvironmentSpec
from fast_agent.utils.action_normalization import parse_boolean_alias

from ._validation import _normalize_provider_section_aliases
from .discovery import DiscoverySettings
from .logging import LoggerSettings, OpenTelemetrySettings, TUISettings
from .mcp import MCPServerSettings, MCPSettings, _migrate_legacy_mcp_settings_values
from .providers import (
    AnthropicSettings,
    AzureSettings,
    BedrockSettings,
    CodexResponsesSettings,
    CopilotSettings,
    DeepSeekSettings,
    GenericSettings,
    GoogleSettings,
    GroqSettings,
    HuggingFaceSettings,
    MetaAISettings,
    MoonshotSettings,
    OpenAISettings,
    OpenResponsesSettings,
    OpenRouterSettings,
    TencentEvalSettings,
    TensorZeroSettings,
    XAISettings,
    ZaiSettings,
)
from .shell import (
    CacheWarmSettings,
    CompactionSettings,
    ProgrammaticToolCallingSettings,
    ShellSettings,
)


class McpSkillsRuntimeSettings(BaseModel):
    """Configuration for runtime Skills over MCP (SEP-2640)."""

    enabled: bool = True
    """Expose runtime MCP skills (<fastagent:mcp-skills> + read_mcp_skill) from capable servers."""

    allow_dynamic: bool = True
    """Allow runtime loading of skills with `resources: "dynamic"`. Set False in strict environments."""

    model_config = ConfigDict(extra="ignore")


class SkillsSettings(BaseModel):
    """Configuration for the skills directory override."""

    directories: list[str] | None = None
    marketplace_url: str | None = None
    marketplace_urls: list[str] | None = None
    mcp: McpSkillsRuntimeSettings = Field(default_factory=McpSkillsRuntimeSettings)

    @field_validator("mcp", mode="before")
    @classmethod
    def _coerce_mcp_bool(cls, value: Any) -> Any:
        if isinstance(value, bool):
            return McpSkillsRuntimeSettings(enabled=value)
        return value

    model_config = ConfigDict(extra="ignore")


class CardsSettings(BaseModel):
    """Configuration for card pack registry selection."""

    marketplace_url: str | None = None
    marketplace_urls: list[str] | None = None

    model_config = ConfigDict(extra="ignore")


class PluginsSettings(BaseModel):
    """Configuration for command plugin discovery and marketplace selection."""

    enabled: list[str] = Field(default_factory=list)
    marketplace_url: str | None = None
    marketplace_urls: list[str] | None = None
    config: dict[str, dict[str, Any]] = Field(default_factory=dict)
    tools_enabled: dict[str, bool] = Field(default_factory=dict)

    model_config = ConfigDict(extra="ignore")


class HarnessAppSettings(BaseModel):
    """Configuration for the harness application boundary."""

    entrypoint: str | None = None
    """Import path for a custom harness app factory, as module:function."""

    model_config = ConfigDict(extra="ignore")


class ACPSettings(BaseModel):
    """Configuration for ACP (Agent Client Protocol) server behavior."""

    use_client_tools: bool = Field(
        default=False,
        description=(
            "Opt in to delegating shell and filesystem tools to the ACP client when "
            "the client advertises terminal or fs capabilities. When False (default), "
            "ACP mode keeps fast-agent's native local shell, filesystem, and PTC tools."
        ),
    )
    model_config = ConfigDict(extra="ignore")


class _WithoutAmbiguousHomeSource(PydanticBaseSettingsSource):
    """Filter HOME-derived ``home`` values from env and dotenv settings sources."""

    def __init__(self, source: PydanticBaseSettingsSource) -> None:
        super().__init__(source.settings_cls)
        self._source = source

    def __call__(self) -> dict[str, Any]:
        values = self._source()
        if "home" not in values:
            return values
        filtered = dict(values)
        filtered.pop("home")
        return filtered

    def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
        if field_name == "home":
            return None, field_name, False
        return self._source.get_field_value(field, field_name)


DEFAULT_SESSION_HISTORY_WINDOW: Final = 30


class HerdrSettings(BaseModel):
    """Settings for native Herdr coordination tools."""

    enabled: bool | Literal["auto"] = "auto"


class ImageGenSettings(BaseModel):
    """Settings for the built-in image generation and editing tools."""

    model: str | None = None
    """Default image generation model spec (e.g. codexresponses.gpt-image-2.6-flare, xai.grok-imagine-image-2.0, google.gemini-nano-banana-3)."""

    output_dir: str | None = None
    """Directory where auto-saved images are written (defaults to <environment_dir>/images)."""

    complexity: Literal["low", "medium", "high"] | None = None
    """Default image complexity for OpenAI GPT-Image-2.6 models."""

    resolution: Literal["1k", "2k", "4k", "8k"] | None = None
    """Default image resolution for xAI Imagine (1k/2k) and Google Nano Banana (1k/2k/4k, plus 8k on gemini-nano-banana-3) models."""


class RepetitionGuardSettings(BaseModel):
    """Global policy for detecting runaway repetition on supported requests."""

    enabled: bool = True
    max_replacements: int = Field(default=3, strict=True, ge=0, le=3)
    """Replacement generations, including the plain retry. Zero stops without retrying."""

    recover_reasoning_exhaustion: bool = True
    """Allow one recovery from an eligible reasoning-only output limit, independent of exact repetition."""

    @field_validator("max_replacements", mode="before")
    @classmethod
    def _parse_max_replacements(cls, value: object) -> object:
        # Nested environment settings arrive as strings.
        if isinstance(value, str) and re.fullmatch(r"[0-9]+", value):
            return int(value)
        return value

    def enabled_for_request(self, override: bool | None) -> bool:
        """A request may opt out, but cannot override a global veto."""
        return self.enabled and override is not False


class Settings(BaseSettings):
    """
    Settings class for the fast-agent application.
    """

    model_config = SettingsConfigDict(
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="allow",
        nested_model_default_partial_update=True,
    )  # Customize the behavior of settings here

    @staticmethod
    def _without_ambiguous_home_source(
        source: PydanticBaseSettingsSource,
    ) -> PydanticBaseSettingsSource:
        return _WithoutAmbiguousHomeSource(source)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            cls._without_ambiguous_home_source(env_settings),
            cls._without_ambiguous_home_source(dotenv_settings),
            file_secret_settings,
        )

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_mcp_settings(cls, values: Any) -> Any:
        values = _normalize_provider_section_aliases(values)
        if isinstance(values, dict):
            removed = sorted({"mcp_ui_mode", "mcp_ui_output_dir"} & values.keys())
            if removed:
                keys = ", ".join(f"`{key}`" for key in removed)
                raise ValueError(
                    f"{keys} were removed in fast-agent 0.10. Remove them and use MCP Apps "
                    "or OpenAI Apps SDK integration metadata instead."
                )
        return _migrate_legacy_mcp_settings_values(values)

    mcp: MCPSettings | None = Field(default_factory=MCPSettings)
    """MCP config, such as MCP servers"""

    acp: ACPSettings = Field(default_factory=ACPSettings)
    """ACP (Agent Client Protocol) server settings."""

    herdr: HerdrSettings = Field(default_factory=HerdrSettings)
    """Native Herdr coordination tool settings."""

    image_gen: ImageGenSettings = Field(default_factory=ImageGenSettings)
    """Built-in image generation and editing tool settings."""

    harness_app: HarnessAppSettings = Field(default_factory=HarnessAppSettings)
    """Harness application boundary configuration."""

    execution_engine: Literal["asyncio"] = "asyncio"
    """Execution engine for the fast-agent application"""

    home: str | None = None
    """Base directory for fast-agent runtime data (defaults to .fast-agent)."""

    default_model: str | None = None
    """
    Default model for agents. Format is provider.model?reasoning=<value>,
    for example openai.o3-mini?reasoning=high.
    Built-in model presets are provided for common models e.g. sonnet, haiku, gpt-4.1, o3-mini etc.
    If not set, FAST_AGENT_MODEL is used. Unattended runs require an agent model,
    default_model, --model, or FAST_AGENT_MODEL.
    """

    model_references: dict[str, dict[str, str]] = Field(default_factory=dict)
    """Model references grouped by namespace (e.g. $system.default)."""

    environments: dict[str, EnvironmentSpec] = Field(default_factory=dict)
    """Named execution environment definitions."""

    default_environment: str = "local"
    """Default named execution environment. The implicit default is local."""

    model_source: str | None = None
    """Where the default model was resolved from for the current run, if noteworthy."""

    cli_model_override: str | None = None
    """Model override supplied by the CLI for the current run, if any."""

    session_history: bool = True
    """Persist session history in the environment sessions folder (default: True)."""

    session_history_window: int = DEFAULT_SESSION_HISTORY_WINDOW
    """Maximum number of sessions to keep in the rolling window (0 disables pruning)."""

    git_aware: bool = False
    """Persist git repository provenance in session snapshots and trace exports."""

    compaction: CompactionSettings = Field(default_factory=CompactionSettings)
    """History compaction settings (auto trigger threshold, retained turns, prompt)."""

    cache_warm: CacheWarmSettings = Field(default_factory=CacheWarmSettings)
    """Prompt-cache keep-warm settings (automatic warming, window, interval)."""

    copilot: CopilotSettings = Field(default_factory=CopilotSettings)

    anthropic: AnthropicSettings | None = None
    """Settings for using Anthropic models in the fast-agent application"""

    otel: OpenTelemetrySettings | None = OpenTelemetrySettings()
    """OpenTelemetry logging settings for the fast-agent application"""

    openai: OpenAISettings | None = None
    """Settings for using OpenAI models in the fast-agent application"""

    responses: OpenAISettings | None = None
    """Settings for using OpenAI Responses models in the fast-agent application"""

    openresponses: OpenResponsesSettings | None = None
    """Settings for using Open Responses models in the fast-agent application"""

    codexresponses: CodexResponsesSettings | None = None
    """Settings for using Codex Responses models in the fast-agent application"""

    deepseek: DeepSeekSettings | None = None
    """Settings for using DeepSeek's Responses API"""

    zai: ZaiSettings | None = None
    """Settings for using Z.ai models in the fast-agent application"""

    moonshot: MoonshotSettings | None = None
    """Settings for using Moonshot models in the fast-agent application"""

    tencent_eval: TencentEvalSettings | None = None
    """Settings for using Tencent Eval models in the fast-agent application"""

    google: GoogleSettings | None = None
    """Settings for using DeepSeek models in the fast-agent application"""

    xai: XAISettings | None = None
    """Settings for using xAI Grok models in the fast-agent application"""

    metaai: MetaAISettings | None = None
    """Settings for using MetaAI Muse models in the fast-agent application"""

    openrouter: OpenRouterSettings | None = None
    """Settings for using OpenRouter models in the fast-agent application"""

    generic: GenericSettings | None = None
    """Settings for using Generic models in the fast-agent application"""

    tensorzero: TensorZeroSettings | None = None
    """Settings for using TensorZero inference gateway"""

    azure: AzureSettings | None = None
    """Settings for using Azure OpenAI Service in the fast-agent application"""

    aliyun: OpenAISettings | None = None
    """Settings for using Aliyun OpenAI Service in the fast-agent application"""

    bedrock: BedrockSettings | None = None
    """Settings for using AWS Bedrock models in the fast-agent application"""

    hf: HuggingFaceSettings | None = None
    """Settings for HuggingFace authentication (used for MCP connections)"""

    groq: GroqSettings | None = None
    """Settings for using the Groq provider in the fast-agent application"""

    logger: LoggerSettings = Field(default_factory=LoggerSettings)
    """Logger settings for the fast-agent application"""

    skills: SkillsSettings = Field(default_factory=SkillsSettings)
    """Local skills discovery and selection settings."""

    cards: CardsSettings = Field(default_factory=CardsSettings)
    """Card pack registry selection settings."""

    plugins: PluginsSettings = Field(default_factory=PluginsSettings)
    """Command plugin selection and marketplace settings."""

    discovery: DiscoverySettings = Field(default_factory=DiscoverySettings)
    """Native /discover registry, site, and network policy settings."""

    tui: TUISettings = Field(default_factory=TUISettings)
    """Interactive TUI settings."""

    commands: dict[str, PluginCommandActionSpec] | None = None
    """Global plugin command actions loaded from fast-agent.yaml."""

    shell_execution: ShellSettings = Field(default_factory=ShellSettings)
    """Shell execution timeout and warning settings."""

    ptc: ProgrammaticToolCallingSettings = Field(default_factory=ProgrammaticToolCallingSettings)
    """Programmatic tool calling: call tools from sandboxed Python code."""

    repetition_guard: RepetitionGuardSettings = Field(default_factory=RepetitionGuardSettings)

    provider_tls_trust: Literal["auto", "system", "certifi"] = "auto"
    """CA trust for OpenAI-compatible, Azure OpenAI, Anthropic, Vertex Claude and Copilot inference."""

    llm_retries: int = 2
    """
    Number of times to retry transient LLM API errors.
    Defaults to 2; can be overridden via config or FAST_AGENT_RETRIES env.
    """

    _config_file: str | None = PrivateAttr(default=None)
    _fast_agent_home: str | None = PrivateAttr(default=None)
    _fast_agent_home_source: str | None = PrivateAttr(default=None)
    _fast_agent_global_plugin_home: str | None = PrivateAttr(default=None)
    _fast_agent_no_home: bool = PrivateAttr(default=False)
    _fast_agent_settings_source: Literal["manual", "discovered"] = PrivateAttr(default="manual")
    _quiet: bool = PrivateAttr(default=False)
    _mcp_startup_mode: Literal["strict", "one-shot", "interactive"] = PrivateAttr(default="strict")
    _herdr_interactive: bool = PrivateAttr(default=False)
    _herdr_override: bool | None = PrivateAttr(default=None)
    _herdr_worker_parent: str | None = PrivateAttr(default=None)
    _logger_path_explicit: bool = PrivateAttr(default=False)
    _plugin_post_user_turn: tuple[PluginPostUserTurnSpec, ...] = PrivateAttr(default=())
    _plugin_tool_call_review: tuple[PluginToolCallReviewSpec, ...] = PrivateAttr(default=())
    _plugin_tools: tuple[PluginToolSpec, ...] = PrivateAttr(default=())

    def __init__(self, **values: Any) -> None:
        # BaseSettings expands nested models to all defaults before merging env
        # values. Keep a policy-only section equivalent to its YAML form.
        generic = values.get("generic")
        if isinstance(generic, GenericSettings) and generic.image_policy_only:
            values["generic"] = generic.model_dump(exclude_unset=True)
        # A project opting out of checked, canonical PTC also opts out of
        # PTC__FUNCTION_PERSISTENCE. An explicit conflicting opt-in still fails validation.
        ptc = values.get("ptc")
        if isinstance(ptc, dict) and (
            ptc.get("function_names") == "profile"
            or any(
                parse_boolean_alias(str(ptc[key])) is False
                for key in ("enabled", "type_check")
                if key in ptc
            )
        ):
            values["ptc"] = {"function_persistence": "off", **ptc}
        raw_mcp = values.get("mcp")
        if isinstance(raw_mcp, MCPSettings):
            values = _migrate_legacy_mcp_settings_values(values)
        elif isinstance(raw_mcp, dict) and isinstance(servers := raw_mcp.get("servers"), dict):
            # Preserve omission of transport and inherited defaults on typed entries.
            typed = {
                key: server._settings_input(key)
                for key, server in servers.items()
                if isinstance(server, MCPServerSettings)
            }
            if typed:
                values["mcp"] = {**raw_mcp, "servers": servers | typed}
        raw_logger = values.get("logger")
        nested_model_path_explicit = (
            "path" in raw_logger.model_fields_set
            if isinstance(raw_logger, LoggerSettings)
            else None
        )
        super().__init__(**values)
        if self.mcp is not None and isinstance(raw_mcp, MCPSettings):
            self.mcp.server_declarations.update(raw_mcp.server_declarations)
        self._logger_path_explicit = (
            nested_model_path_explicit
            if nested_model_path_explicit is not None
            else "path" in self.logger.model_fields_set
        )

    def child_environment(self, *, base: dict[str, str]) -> dict[str, str]:
        """Apply this configuration's home policy to an explicit child environment."""
        from fast_agent.home import build_child_environment

        return build_child_environment(
            active_home=self._fast_agent_home,
            no_home=self._fast_agent_no_home,
            base=base,
        )

    @field_validator("commands", mode="before")
    @classmethod
    def _validate_plugin_commands(cls, value: Any) -> dict[str, PluginCommandActionSpec] | None:
        return parse_plugin_command_action_specs(value, source="fast-agent.yaml")

    @field_validator("model_references")
    @classmethod
    def _validate_model_references(
        cls,
        value: dict[str, dict[str, str]],
    ) -> dict[str, dict[str, str]]:
        """Validate model reference namespace/key names and normalize values."""
        valid_name = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
        normalized: dict[str, dict[str, str]] = {}

        for namespace, entries in value.items():
            if not valid_name.fullmatch(namespace):
                raise ValueError(
                    "model_references namespace names must match [A-Za-z_][A-Za-z0-9_-]*"
                )

            normalized_entries: dict[str, str] = {}
            for key, model in entries.items():
                if not valid_name.fullmatch(key):
                    raise ValueError("model_references keys must match [A-Za-z_][A-Za-z0-9_-]*")

                model_value = model.strip()
                if not model_value:
                    raise ValueError(
                        f"model_references.{namespace}.{key} must be a non-empty model string"
                    )
                normalized_entries[key] = model_value

            normalized[namespace] = normalized_entries

        return normalized

    @model_validator(mode="after")
    def _validate_environment_names(self) -> "Settings":
        for name in self.environments:
            if name.startswith("_"):
                raise ValueError("Environment names starting with '_' are reserved.")
            if not name.strip():
                raise ValueError("Environment names must be non-empty.")

        if (
            self.default_environment != "local"
            and self.default_environment not in self.environments
        ):
            valid_names = sorted({"local", *self.environments})
            choices = ", ".join(valid_names)
            raise ValueError(
                f"default_environment '{self.default_environment}' is not configured. "
                f"Valid environments: {choices}"
            )
        return self
