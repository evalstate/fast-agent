from dataclasses import dataclass
from typing import Literal, TypeGuard

from fast_agent.commands.mcp_command_intents import ToolsCacheQuery
from fast_agent.mcp.connect_targets import (
    McpConnectMode,
    ParsedMcpConnectRequest,
    render_normalized_target,
)


class CommandBase:
    """Marker base for command payloads; each subclass declares a frozen `kind` literal."""


@dataclass(frozen=True, slots=True)
class ShowUsageCommand(CommandBase):
    kind: Literal["show_usage"] = "show_usage"


@dataclass(frozen=True, slots=True)
class ShowSystemCommand(CommandBase):
    kind: Literal["show_system"] = "show_system"


@dataclass(frozen=True, slots=True)
class ShowMarkdownCommand(CommandBase):
    kind: Literal["show_markdown"] = "show_markdown"


@dataclass(frozen=True, slots=True)
class ShowMcpStatusCommand(CommandBase):
    kind: Literal["show_mcp_status"] = "show_mcp_status"


@dataclass(frozen=True, slots=True)
class EnvironmentCommand(CommandBase):
    kind: Literal["environment"] = "environment"


@dataclass(frozen=True, slots=True)
class ProcessCommand(CommandBase):
    show_history: bool = False
    attach_process_id: str | None = None
    terminate_process_id: str | None = None
    kind: Literal["process"] = "process"


@dataclass(frozen=True, slots=True)
class EventsCommand(CommandBase):
    argument: str | None = None
    kind: Literal["events"] = "events"


@dataclass(frozen=True, slots=True)
class TasksCommand(CommandBase):
    argument: str | None = None
    kind: Literal["tasks"] = "tasks"


@dataclass(frozen=True, slots=True)
class A2ACommand(CommandBase):
    action: str
    argument: str | None
    error: str | None = None
    kind: Literal["a2a_command"] = "a2a_command"


@dataclass(frozen=True, slots=True)
class ImageGenCommand(CommandBase):
    action: Literal["sheet", "status", "off", "set", "help"] = "sheet"
    spec: str | None = None
    error: str | None = None
    kind: Literal["image_gen"] = "image_gen"


@dataclass(frozen=True, slots=True)
class DiscoverCommand(CommandBase):
    argument: str | None = None
    preset_kind: Literal["mcp", "skill", "doc", "a2a", "plugin", "catalog", "registry"] | None = (
        None
    )
    error: str | None = None
    kind: Literal["discover"] = "discover"


@dataclass(frozen=True, slots=True)
class CheckCommand(CommandBase):
    argument: str | None = None
    kind: Literal["check"] = "check"


@dataclass(frozen=True, slots=True)
class CommandsCommand(CommandBase):
    argument: str | None = None
    kind: Literal["commands"] = "commands"


@dataclass(frozen=True, slots=True)
class McpListCommand(CommandBase):
    kind: Literal["mcp_list"] = "mcp_list"


@dataclass(frozen=True, slots=True)
class McpCacheCommand(CommandBase):
    argument: ToolsCacheQuery = ToolsCacheQuery()
    kind: Literal["mcp_cache"] = "mcp_cache"


@dataclass(frozen=True, slots=True)
class McpAttachCommand(CommandBase):
    server_name: str | None
    error: str | None
    kind: Literal["mcp_attach"] = "mcp_attach"


@dataclass(frozen=True, slots=True)
class McpConnectCommand(CommandBase):
    request: ParsedMcpConnectRequest | None
    error: str | None
    resolve_configured_name: bool = False
    kind: Literal["mcp_connect"] = "mcp_connect"

    @property
    def target_text(self) -> str:
        if self.request is None:
            return ""
        return render_normalized_target(self.request.target)

    @property
    def parsed_mode(self) -> McpConnectMode:
        if self.request is None:
            return "stdio"
        return self.request.target.mode

    @property
    def server_name(self) -> str | None:
        if self.request is None:
            return None
        return self.request.target.server_name

    @property
    def auth_token(self) -> str | None:
        if self.request is None:
            return None
        return self.request.options.auth_token

    @property
    def timeout_seconds(self) -> float | None:
        if self.request is None:
            return None
        return self.request.options.timeout_seconds

    @property
    def trigger_oauth(self) -> bool | None:
        if self.request is None:
            return None
        return self.request.options.trigger_oauth

    @property
    def reconnect_on_disconnect(self) -> bool | None:
        if self.request is None:
            return None
        return self.request.options.reconnect_on_disconnect

    @property
    def force_reconnect(self) -> bool:
        if self.request is None:
            return False
        return self.request.options.force_reconnect


@dataclass(frozen=True, slots=True)
class McpDisconnectCommand(CommandBase):
    server_name: str | None
    error: str | None
    kind: Literal["mcp_disconnect"] = "mcp_disconnect"


@dataclass(frozen=True, slots=True)
class McpReconnectCommand(CommandBase):
    server_name: str | None
    error: str | None
    kind: Literal["mcp_reconnect"] = "mcp_reconnect"


@dataclass(frozen=True, slots=True)
class ListToolsCommand(CommandBase):
    argument: str | None = None
    kind: Literal["list_tools"] = "list_tools"


@dataclass(frozen=True, slots=True)
class ListPromptsCommand(CommandBase):
    kind: Literal["list_prompts"] = "list_prompts"


@dataclass(frozen=True, slots=True)
class ListSkillsCommand(CommandBase):
    kind: Literal["list_skills"] = "list_skills"


@dataclass(frozen=True, slots=True)
class HistoryViewCommand(CommandBase):
    agent: str | None
    view: Literal["overview", "table"] = "overview"
    kind: Literal["history_view"] = "history_view"


@dataclass(frozen=True, slots=True)
class ClearCommand(CommandBase):
    kind: Literal["clear_history", "clear_last"]
    agent: str | None


@dataclass(frozen=True, slots=True)
class WarmCommand(CommandBase):
    action: Literal["start", "off", "status", "ping"] = "start"
    minutes: int | None = None
    error: str | None = None
    kind: Literal["warm"] = "warm"


@dataclass(frozen=True, slots=True)
class CompactCommand(CommandBase):
    action: Literal["run", "preview", "prompt"] = "run"
    instructions: str | None = None
    kind: Literal["compact"] = "compact"


@dataclass(frozen=True, slots=True)
class SkillsCommand(CommandBase):
    action: str
    argument: str | None
    kind: Literal["skills_command"] = "skills_command"


@dataclass(frozen=True, slots=True)
class PacksCommand(CommandBase):
    action: str
    argument: str | None
    kind: Literal["packs_command"] = "packs_command"


@dataclass(frozen=True, slots=True)
class PluginsCommand(CommandBase):
    action: str
    argument: str | None
    kind: Literal["plugins_command"] = "plugins_command"


@dataclass(frozen=True, slots=True)
class ModelManagerCommand(CommandBase):
    action: str
    argument: str | None
    kind: Literal["model_manager_command"] = "model_manager_command"


@dataclass(frozen=True, slots=True)
class SelectPromptCommand(CommandBase):
    prompt_name: str | None
    prompt_index: int | None
    kind: Literal["select_prompt"] = "select_prompt"


@dataclass(frozen=True, slots=True)
class SwitchAgentCommand(CommandBase):
    agent_name: str
    kind: Literal["switch_agent"] = "switch_agent"


@dataclass(frozen=True, slots=True)
class HashAgentCommand(CommandBase):
    """Send a message to an agent and return the response to the input buffer."""

    agent_name: str
    message: str
    quiet: bool = False
    kind: Literal["hash_agent"] = "hash_agent"


@dataclass(frozen=True, slots=True)
class SaveHistoryCommand(CommandBase):
    filename: str | None
    kind: Literal["save_history"] = "save_history"


@dataclass(frozen=True, slots=True)
class LoadHistoryCommand(CommandBase):
    filename: str | None
    error: str | None
    kind: Literal["load_history"] = "load_history"


@dataclass(frozen=True, slots=True)
class LoadPromptCommand(CommandBase):
    filename: str | None
    error: str | None
    kind: Literal["load_prompt"] = "load_prompt"


@dataclass(frozen=True, slots=True)
class HistoryRewindCommand(CommandBase):
    turn_index: int | None
    error: str | None
    kind: Literal["history_rewind"] = "history_rewind"


@dataclass(frozen=True, slots=True)
class HistoryReviewCommand(CommandBase):
    turn_index: int | None
    error: str | None
    action: Literal["detail", "review"] = "detail"
    kind: Literal["history_review"] = "history_review"


@dataclass(frozen=True, slots=True)
class HistoryFixCommand(CommandBase):
    agent: str | None
    kind: Literal["history_fix"] = "history_fix"


@dataclass(frozen=True, slots=True)
class HistoryWebClearCommand(CommandBase):
    agent: str | None
    kind: Literal["history_webclear"] = "history_webclear"


@dataclass(frozen=True, slots=True)
class CardCommand(CommandBase):
    action: Literal["show", "load"]
    source: str | None
    agent_name: str | None
    as_tool: bool
    error: str | None
    kind: Literal["card_command"] = "card_command"


@dataclass(frozen=True, slots=True)
class ReloadAgentsCommand(CommandBase):
    kind: Literal["reload_agents"] = "reload_agents"


@dataclass(frozen=True, slots=True)
class AgentCommand(CommandBase):
    action: Literal["status", "list", "use", "tool_add", "tool_remove"]
    agent_name: str | None
    error: str | None
    kind: Literal["agent_command"] = "agent_command"


@dataclass(frozen=True, slots=True)
class SubagentsCommand(CommandBase):
    action: str
    error: str | None = None
    kind: Literal["subagents_command"] = "subagents_command"


@dataclass(frozen=True, slots=True)
class ListSessionsCommand(CommandBase):
    show_help: bool = False
    kind: Literal["list_sessions"] = "list_sessions"
    # None keeps the native list; "" opens an unfiltered browser if installed.
    browser_arguments: str | None = None


@dataclass(frozen=True, slots=True)
class CreateSessionCommand(CommandBase):
    session_name: str | None
    kind: Literal["create_session"] = "create_session"


@dataclass(frozen=True, slots=True)
class SwitchSessionCommand(CommandBase):
    session_name: str
    kind: Literal["switch_session"] = "switch_session"


@dataclass(frozen=True, slots=True)
class ResumeSessionCommand(CommandBase):
    session_id: str | None
    kind: Literal["resume_session"] = "resume_session"


@dataclass(frozen=True, slots=True)
class TitleSessionCommand(CommandBase):
    title: str
    kind: Literal["title_session"] = "title_session"


@dataclass(frozen=True, slots=True)
class ForkSessionCommand(CommandBase):
    title: str | None
    kind: Literal["fork_session"] = "fork_session"


@dataclass(frozen=True, slots=True)
class ClearSessionsCommand(CommandBase):
    target: str | None
    kind: Literal["clear_sessions"] = "clear_sessions"


@dataclass(frozen=True, slots=True)
class PinSessionCommand(CommandBase):
    title: str | None
    kind: Literal["pin_session"] = "pin_session"


@dataclass(frozen=True, slots=True)
class UnpinSessionCommand(CommandBase):
    kind: Literal["unpin_session"] = "unpin_session"


@dataclass(frozen=True, slots=True)
class ExportSessionCommand(CommandBase):
    target: str | None
    agent_name: str | None
    output_path: str | None
    hf_url: str | None
    hf_dataset: str | None
    hf_dataset_path: str | None
    privacy_filter: bool
    privacy_filter_path: str | None
    download_privacy_filter: bool
    privacy_filter_device: str | None
    privacy_filter_variant: str | None
    show_redactions: bool
    show_help: bool
    error: str | None
    export_format: str = "codex"
    kind: Literal["export_session"] = "export_session"


@dataclass(frozen=True, slots=True)
class ShellCommand(CommandBase):
    """Execute a shell command directly."""

    command: str
    local: bool = False
    interactive: bool = False
    output_to_prompt: bool = False
    kind: Literal["shell_command"] = "shell_command"


@dataclass(frozen=True, slots=True)
class AttachCommand(CommandBase):
    paths: tuple[str, ...]
    clear: bool = False
    error: str | None = None
    kind: Literal["attach_command"] = "attach_command"


@dataclass(frozen=True, slots=True)
class ModelReasoningCommand(CommandBase):
    value: str | None
    kind: Literal["model_reasoning"] = "model_reasoning"


@dataclass(frozen=True, slots=True)
class ModelStatusCommand(CommandBase):
    value: None = None
    kind: Literal["model_status"] = "model_status"


@dataclass(frozen=True, slots=True)
class ModelTaskBudgetCommand(CommandBase):
    value: str | None
    kind: Literal["model_task_budget"] = "model_task_budget"


@dataclass(frozen=True, slots=True)
class ModelVerbosityCommand(CommandBase):
    value: str | None
    kind: Literal["model_verbosity"] = "model_verbosity"


@dataclass(frozen=True, slots=True)
class ModelFastCommand(CommandBase):
    value: str | None
    kind: Literal["model_fast"] = "model_fast"


@dataclass(frozen=True, slots=True)
class ModelWebSearchCommand(CommandBase):
    value: str | None
    kind: Literal["model_web_search"] = "model_web_search"


@dataclass(frozen=True, slots=True)
class ModelXSearchCommand(CommandBase):
    value: str | None
    kind: Literal["model_x_search"] = "model_x_search"


@dataclass(frozen=True, slots=True)
class ModelWebFetchCommand(CommandBase):
    value: str | None
    kind: Literal["model_web_fetch"] = "model_web_fetch"


@dataclass(frozen=True, slots=True)
class ModelSwitchCommand(CommandBase):
    value: str | None
    kind: Literal["model_switch"] = "model_switch"


@dataclass(frozen=True, slots=True)
class InterruptCommand(CommandBase):
    """Represents a Ctrl+C user interrupt captured by the prompt layer."""

    kind: Literal["interrupt"] = "interrupt"


@dataclass(frozen=True, slots=True)
class EOFCommand(CommandBase):
    """Represents a Ctrl+D end-of-file event captured by the prompt layer."""

    kind: Literal["eof"] = "eof"


@dataclass(frozen=True, slots=True)
class EventWakeCommand(CommandBase):
    """Represents an MCP event that ended an idle prompt to start a turn."""

    buffer_text: str = ""
    kind: Literal["event_wake"] = "event_wake"


@dataclass(frozen=True, slots=True)
class UnknownCommand(CommandBase):
    command: str
    kind: Literal["unknown_command"] = "unknown_command"


@dataclass(frozen=True, slots=True)
class CommandError(CommandBase):
    message: str
    kind: Literal["command_error"] = "command_error"


CommandPayload = (
    ShowUsageCommand
    | ShowSystemCommand
    | ShowMarkdownCommand
    | ShowMcpStatusCommand
    | EnvironmentCommand
    | ProcessCommand
    | EventsCommand
    | TasksCommand
    | A2ACommand
    | ImageGenCommand
    | DiscoverCommand
    | CheckCommand
    | CommandsCommand
    | McpListCommand
    | McpCacheCommand
    | McpAttachCommand
    | McpConnectCommand
    | McpDisconnectCommand
    | McpReconnectCommand
    | ListToolsCommand
    | ListPromptsCommand
    | ListSkillsCommand
    | HistoryViewCommand
    | ClearCommand
    | CompactCommand
    | WarmCommand
    | SkillsCommand
    | PacksCommand
    | PluginsCommand
    | ModelManagerCommand
    | SelectPromptCommand
    | SwitchAgentCommand
    | HashAgentCommand
    | SaveHistoryCommand
    | LoadHistoryCommand
    | LoadPromptCommand
    | HistoryRewindCommand
    | HistoryReviewCommand
    | HistoryFixCommand
    | HistoryWebClearCommand
    | CardCommand
    | ReloadAgentsCommand
    | AgentCommand
    | SubagentsCommand
    | ListSessionsCommand
    | CreateSessionCommand
    | SwitchSessionCommand
    | ResumeSessionCommand
    | TitleSessionCommand
    | ForkSessionCommand
    | ClearSessionsCommand
    | PinSessionCommand
    | UnpinSessionCommand
    | ExportSessionCommand
    | ShellCommand
    | AttachCommand
    | ModelReasoningCommand
    | ModelStatusCommand
    | ModelTaskBudgetCommand
    | ModelVerbosityCommand
    | ModelFastCommand
    | ModelWebSearchCommand
    | ModelXSearchCommand
    | ModelWebFetchCommand
    | ModelSwitchCommand
    | InterruptCommand
    | EOFCommand
    | EventWakeCommand
    | CommandError
    | UnknownCommand
)


def is_command_payload(value: object) -> TypeGuard[CommandPayload]:
    return isinstance(value, CommandBase)
