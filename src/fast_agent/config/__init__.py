"""
Reading settings from environment variables and providing a settings object
for the application configuration.
"""

from fast_agent.command_actions import PluginCommandActionSpec
from fast_agent.core.exceptions import ConfigFileError
from fast_agent.home import (
    ConfigDiscoveryResult,
    discover_config_files,
    find_config_in_directory,
    resolve_fast_agent_home,
)
from fast_agent.llm.reasoning_effort import ReasoningEffortSetting
from fast_agent.llm.structured_output_mode import StructuredOutputMode
from fast_agent.llm.text_verbosity import TextVerbosityLevel
from fast_agent.mcp.server_declaration import MCPServerDeclaration
from fast_agent.plugins.models import (
    PluginContributions,
    PluginPostUserTurnSpec,
    PluginToolCallReviewSpec,
)
from fast_agent.tools.environment_config import EnvironmentSpec
from fast_agent.tools.shell_profiles import ShellToolProfile
from fast_agent.types.streaming import StreamingMode
from fast_agent.utils.transports import McpClientTransport

from ._validation import deep_merge
from .loading import (
    _enabled_plugin_sources as _enabled_plugin_sources,
)
from .loading import (
    _EnabledPluginSources as _EnabledPluginSources,
)
from .loading import (
    _load_enabled_plugin_contributions_from_root as _load_enabled_plugin_contributions_from_root,
)
from .loading import (
    apply_isolation,
    get_settings,
    load_implicit_settings,
    load_layered_model_settings,
    load_yaml_mapping,
    resolve_env_vars,
    resolve_global_plugin_home_path,
    update_global_settings,
)
from .logging import (
    LoggerSettings,
    OpenTelemetrySettings,
    TerminalImageSettings,
    TerminalImageSize,
    ToolDisplaySettings,
    TUISettings,
)
from .mcp import (
    MCPClientSettings,
    MCPDefaultsSettings,
    MCPDiagnosticsSettings,
    MCPElicitationSettings,
    MCPEventSubscriptionSettings,
    MCPRootSettings,
    MCPSamplingSettings,
    MCPServerAuthSettings,
    MCPServerSettings,
    MCPSettings,
    MCPTimelineSettings,
)
from .providers import (
    DEFAULT_HUGGINGFACE_MAX_REQUEST_BYTES,
    HUGGINGFACE_DEFAULT_MODEL,
    MOONSHOT_DEFAULT_MODEL,
    NATIVE_COMPACTION_DEFAULT,
    TENCENT_EVAL_DEFAULT_MODEL,
    AnthropicSettings,
    AtlasCloudSettings,
    AnthropicUserLocationSettings,
    AnthropicVertexSettings,
    AnthropicWebFetchSettings,
    AnthropicWebSearchSettings,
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
    MetaAIWebSearchSettings,
    MoonshotSettings,
    OpenAISettings,
    OpenAIUserLocationSettings,
    OpenAIWebSearchSettings,
    OpenResponsesSettings,
    OpenRouterSettings,
    ResponsesProviderSettingsBase,
    TencentEvalSettings,
    TensorZeroSettings,
    XAISettings,
    XAIWebSearchSettings,
    ZaiSettings,
)
from .settings import (
    DEFAULT_SESSION_HISTORY_WINDOW,
    ACPSettings,
    CardsSettings,
    HarnessAppSettings,
    ImageGenSettings,
    PluginsSettings,
    Settings,
    SkillsSettings,
)
from .shell import (
    SHELL_WRITE_TEXT_FILE_MODE_HELP,
    SHELL_WRITE_TEXT_FILE_MODES,
    CacheWarmSettings,
    CompactionSettings,
    ProgrammaticToolCallingSettings,
    ShellSettings,
    ShellWriteTextFileMode,
    normalize_shell_write_text_file_mode,
)

# Global settings object (kept on package root as a test/runtime reset seam).
_settings: Settings | None = None

__all__ = [
    "ACPSettings",
    "AnthropicSettings",
    "AtlasCloudSettings",
    "AnthropicUserLocationSettings",
    "AnthropicVertexSettings",
    "AnthropicWebFetchSettings",
    "AnthropicWebSearchSettings",
    "AzureSettings",
    "BedrockSettings",
    "CacheWarmSettings",
    "CardsSettings",
    "CodexResponsesSettings",
    "CompactionSettings",
    "ConfigDiscoveryResult",
    "ConfigFileError",
    "CopilotSettings",
    "DEFAULT_HUGGINGFACE_MAX_REQUEST_BYTES",
    "DEFAULT_SESSION_HISTORY_WINDOW",
    "DeepSeekSettings",
    "EnvironmentSpec",
    "GenericSettings",
    "GoogleSettings",
    "GroqSettings",
    "HUGGINGFACE_DEFAULT_MODEL",
    "HarnessAppSettings",
    "HuggingFaceSettings",
    "ImageGenSettings",
    "LoggerSettings",
    "MCPClientSettings",
    "MCPDefaultsSettings",
    "MCPDiagnosticsSettings",
    "MCPElicitationSettings",
    "MCPEventSubscriptionSettings",
    "MCPRootSettings",
    "MCPSamplingSettings",
    "MCPServerAuthSettings",
    "MCPServerDeclaration",
    "MCPServerSettings",
    "MCPSettings",
    "MCPTimelineSettings",
    "MOONSHOT_DEFAULT_MODEL",
    "McpClientTransport",
    "MetaAISettings",
    "MetaAIWebSearchSettings",
    "MoonshotSettings",
    "NATIVE_COMPACTION_DEFAULT",
    "OpenAISettings",
    "OpenAIUserLocationSettings",
    "OpenAIWebSearchSettings",
    "OpenResponsesSettings",
    "OpenRouterSettings",
    "OpenTelemetrySettings",
    "PluginCommandActionSpec",
    "PluginContributions",
    "PluginPostUserTurnSpec",
    "PluginToolCallReviewSpec",
    "PluginsSettings",
    "ProgrammaticToolCallingSettings",
    "ReasoningEffortSetting",
    "ResponsesProviderSettingsBase",
    "SHELL_WRITE_TEXT_FILE_MODES",
    "SHELL_WRITE_TEXT_FILE_MODE_HELP",
    "Settings",
    "ShellSettings",
    "ShellToolProfile",
    "ShellWriteTextFileMode",
    "SkillsSettings",
    "StreamingMode",
    "StructuredOutputMode",
    "TENCENT_EVAL_DEFAULT_MODEL",
    "TUISettings",
    "TencentEvalSettings",
    "TensorZeroSettings",
    "TerminalImageSettings",
    "TerminalImageSize",
    "TextVerbosityLevel",
    "ToolDisplaySettings",
    "XAISettings",
    "XAIWebSearchSettings",
    "ZaiSettings",
    "apply_isolation",
    "deep_merge",
    "discover_config_files",
    "find_config_in_directory",
    "get_settings",
    "load_implicit_settings",
    "load_layered_model_settings",
    "load_yaml_mapping",
    "normalize_shell_write_text_file_mode",
    "resolve_env_vars",
    "resolve_fast_agent_home",
    "resolve_global_plugin_home_path",
    "update_global_settings",
]
