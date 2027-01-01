"""Tests for AgentCompleter sub-completion functionality."""

import asyncio
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from mcp_types import Completion as MCPCompletion
from mcp_types import ListToolsResult, ResourceTemplate, TextContent, Tool
from prompt_toolkit.completion import CompleteEvent, Completion
from prompt_toolkit.document import Document

import fast_agent.config as config_module
from fast_agent.cards.manager import InstalledCardPackSource, write_installed_card_pack_source
from fast_agent.commands.command_catalog import (
    command_action_names,
    command_action_tokens,
    get_command_action_spec,
    get_command_spec,
)
from fast_agent.commands.mcp_command_intents import (
    MCP_TOP_LEVEL_ACTION_DESCRIPTIONS,
)
from fast_agent.config import (
    CardsSettings,
    MCPServerSettings,
    MCPSettings,
    PluginsSettings,
    Settings,
    SkillsSettings,
    get_settings,
    update_global_settings,
)
from fast_agent.llm.reasoning_effort import ReasoningEffortSetting, ReasoningEffortSpec
from fast_agent.llm.text_verbosity import TextVerbositySpec
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.plugins.models import InstalledPluginSource
from fast_agent.plugins.provenance import write_installed_plugin_source
from fast_agent.session import SessionManager, reset_session_manager
from fast_agent.skills.mcp_registry import McpRegistrySkill, McpSkillRegistry
from fast_agent.skills.models import (
    DEFAULT_SKILL_REGISTRIES,
    InstalledSkillSource,
)
from fast_agent.skills.provenance import (
    write_installed_skill_source,
)
from fast_agent.ui.enhanced_prompt import AgentCompleter
from fast_agent.ui.prompt import completion_sources
from fast_agent.utils.async_utils import run_in_thread

if TYPE_CHECKING:
    from fast_agent.core.agent_app import AgentApp

_VALID_SHA256_FINGERPRINT = "sha256:" + ("0" * 64)


class _McpAgentStub:
    def __init__(self, attached: list[str]) -> None:
        self.aggregator = self
        self._attached = attached

    def list_attached_servers(self) -> list[str]:
        return list(self._attached)


class _ProviderStub:
    def __init__(self, agent: object) -> None:
        self._agent_obj = agent

    def _agent(self, _name: str) -> object:
        return self._agent_obj


class _ToolAgentStub:
    async def list_tools(self) -> ListToolsResult:
        return ListToolsResult(
            tools=[
                Tool(
                    name="search",
                    description="Search indexed documents",
                    input_schema={"type": "object"},
                ),
                Tool(name="read_file", input_schema={"type": "object"}),
            ]
        )


class _CapabilityLlmStub:
    reasoning_effort_spec = None
    text_verbosity_spec = None
    service_tier_supported = False
    available_service_tiers: tuple[str, ...] = ()
    task_budget_supported = False
    web_search_supported = False
    x_search_supported = False
    web_fetch_supported = False
    web_search_enabled = False
    x_search_enabled = False
    web_fetch_enabled = False


def _complete(text: str, completer: AgentCompleter | None = None) -> list[Completion]:
    target = completer if completer is not None else AgentCompleter(agents=["agent1"])
    return list(target.get_completions(Document(text, cursor_position=len(text)), None))


def _complete_names(text: str, completer: AgentCompleter | None = None) -> list[str]:
    return [c.text for c in _complete(text, completer)]


def _capability_completer(**llm_attrs: Any) -> AgentCompleter:
    llm = _CapabilityLlmStub()
    for key, value in llm_attrs.items():
        setattr(llm, key, value)
    return AgentCompleter(
        agents=["agent1"],
        current_agent="agent1",
        agent_provider=cast("AgentApp", _ProviderStub(SimpleNamespace(llm=llm))),
    )


@pytest.fixture
def settings_override():
    old_settings = get_settings()
    reset_sessions = False

    def _apply(update: dict[str, Any], *, reset_session_mgr: bool = False) -> Settings:
        nonlocal reset_sessions
        override = old_settings.model_copy(update=update)
        update_global_settings(override)
        if reset_session_mgr:
            reset_sessions = True
            reset_session_manager()
        return override

    try:
        yield _apply
    finally:
        update_global_settings(old_settings)
        if reset_sessions:
            reset_session_manager()


class _ReasoningLlmStub(_CapabilityLlmStub):
    reasoning_effort_spec = ReasoningEffortSpec(
        kind="effort",
        allowed_efforts=["low", "medium", "high", "xhigh", "max"],
        allow_auto=True,
        allow_toggle_disable=True,
        default=ReasoningEffortSetting(kind="effort", value="auto"),
    )


class _MissingModelCompletionAttrsLlm(_CapabilityLlmStub):
    pass


class _VerbosityLlmStub(_CapabilityLlmStub):
    text_verbosity_spec = TextVerbositySpec(allowed=("low", "medium", "high"), default="medium")


class _MentionAggregatorStub:
    def __init__(self) -> None:
        self._templates = {
            "demo": [
                ResourceTemplate(name="repo", uri_template="repo://items/{id}"),
                ResourceTemplate(name="repo_pair", uri_template="repo://items/{owner}/{repo}"),
                ResourceTemplate(name="repo_resource", uri_template="repo://items/{resourceId}"),
                ResourceTemplate(
                    name="repo_contents",
                    uri_template="repo://{owner}/{repo}/contents{/path*}",
                ),
            ]
        }
        self.last_completion_request: dict[str, object] | None = None

    async def collect_server_status(self):
        return {
            "demo": SimpleNamespace(
                is_connected=True,
                server_capabilities=SimpleNamespace(resources=True),
            )
        }

    def list_attached_servers(self) -> list[str]:
        return ["demo"]

    def list_configured_detached_servers(self) -> list[str]:
        return []

    async def list_resource_templates(self, server_name: str | None = None):
        if server_name:
            return {server_name: self._templates.get(server_name, [])}
        return dict(self._templates)

    async def complete_resource_argument(
        self,
        server_name: str,
        template_uri: str,
        argument_name: str,
        value: str,
        context_args=None,
    ):
        self.last_completion_request = {
            "server_name": server_name,
            "template_uri": template_uri,
            "argument_name": argument_name,
            "value": value,
            "context_args": context_args,
        }
        values = ["123", "789"]
        return MCPCompletion(values=[item for item in values if item.startswith(value)])


class _MentionAgentStub:
    def __init__(self) -> None:
        self.aggregator = _MentionAggregatorStub()

    async def list_resources(self, namespace: str | None = None):
        if namespace == "demo":
            return {"demo": ["repo://items/123", "repo://items/456"]}
        return {}


class _MentionFilteredAggregatorStub(_MentionAggregatorStub):
    async def collect_server_status(self):
        return {
            "demo": SimpleNamespace(
                is_connected=True,
                server_capabilities=SimpleNamespace(resources=True),
            ),
            "offline": SimpleNamespace(
                is_connected=False,
                server_capabilities=SimpleNamespace(resources=True),
            ),
            "nores": SimpleNamespace(
                is_connected=True,
                server_capabilities=SimpleNamespace(resources=None),
            ),
        }


class _MentionFilteredAgentStub(_MentionAgentStub):
    def __init__(self) -> None:
        self.aggregator = _MentionFilteredAggregatorStub()


class _McpSkillRegistryAggregatorStub:
    def cached_mcp_skill_registries(self) -> list[McpSkillRegistry]:
        return [
            McpSkillRegistry(
                server_name="hf",
                server_version="1.2.3",
                skills=[
                    McpRegistrySkill(
                        name="datasets",
                        description="Work with datasets",
                        uri="skill://datasets/SKILL.md",
                        server_name="hf",
                        server_version="1.2.3",
                    ),
                    McpRegistrySkill(
                        name="spaces",
                        description="Work with Spaces",
                        uri="skill://spaces/SKILL.md",
                        server_name="hf",
                        server_version="1.2.3",
                    ),
                ],
            )
        ]


class _McpSkillRegistryAgentStub:
    def __init__(self) -> None:
        self.aggregator = _McpSkillRegistryAggregatorStub()


class _HistoryAgentStub:
    def __init__(self, turn_count: int) -> None:
        self.message_history = [
            message
            for turn_index in range(1, turn_count + 1)
            for message in (
                PromptMessageExtended(
                    role="user",
                    content=[TextContent(type="text", text=f"user turn {turn_index}")],
                ),
                PromptMessageExtended(
                    role="assistant",
                    content=[TextContent(type="text", text=f"assistant turn {turn_index}")],
                ),
            )
        ]


@pytest.mark.asyncio
async def test_classic_completer_yields_native_toolkit_edits() -> None:
    completer = AgentCompleter(agents=["reviewer"])
    edits = [
        edit async for edit in completer.get_completions_async(Document("@rev"), CompleteEvent())
    ]
    (edit,) = edits
    assert isinstance(edit, Completion)
    assert (edit.text, edit.start_position) == ("reviewer", -3)
    assert (edit.display_text, edit.display_meta_text) == ("reviewer", "basic")


def test_model_reasoning_values_prefer_adaptive_label_over_auto() -> None:
    agent = SimpleNamespace(llm=_ReasoningLlmStub())
    completer = AgentCompleter(
        agents=["agent1"],
        current_agent="agent1",
        agent_provider=cast("AgentApp", _ProviderStub(agent)),
    )

    values = completer._resolve_reasoning_values()

    assert "adaptive" in values
    assert "auto" not in values
    assert values.count("adaptive") == 1


def test_model_completion_values_tolerate_missing_optional_attrs() -> None:
    agent = SimpleNamespace(llm=_MissingModelCompletionAttrsLlm())
    completer = AgentCompleter(
        agents=["agent1"],
        current_agent="agent1",
        agent_provider=cast("AgentApp", _ProviderStub(agent)),
    )

    assert completer._resolve_reasoning_values() == []
    assert completer._resolve_task_budget_values() == []
    assert completer._resolve_verbosity_values() == []


def test_model_verbosity_completion_values_use_capability_resolver() -> None:
    agent = SimpleNamespace(llm=_VerbosityLlmStub())
    completer = AgentCompleter(
        agents=["agent1"],
        current_agent="agent1",
        agent_provider=cast("AgentApp", _ProviderStub(agent)),
    )

    assert completer._resolve_verbosity_values() == ["low", "medium", "high"]


def test_tools_completion_lists_verbs_at_top_level_and_tools_under_view() -> None:
    completer = AgentCompleter(
        agents=["agent1"],
        current_agent="agent1",
        agent_provider=cast("AgentApp", _ProviderStub(_ToolAgentStub())),
    )

    top_level = list(
        completer.get_completions(
            Document("/tools "),
            CompleteEvent(completion_requested=True),
        )
    )
    assert [completion.text for completion in top_level] == ["list", "view"]

    view_completions = list(
        completer.get_completions(
            Document("/tools view "),
            CompleteEvent(completion_requested=True),
        )
    )
    assert [completion.text for completion in view_completions] == [
        "search",
        "read_file",
    ]
    assert "Search indexed documents" in str(view_completions[0].display_meta)
    assert "View complete JSON schema" in str(view_completions[1].display_meta)


def test_tools_completion_filters_tool_names() -> None:
    completer = AgentCompleter(
        agents=["agent1"],
        current_agent="agent1",
        agent_provider=cast("AgentApp", _ProviderStub(_ToolAgentStub())),
    )

    completions = list(
        completer.get_completions(
            Document("/tools view RE"),
            CompleteEvent(completion_requested=True),
        )
    )

    assert [completion.text for completion in completions] == ["read_file"]
    assert completions[0].start_position == -2


def test_human_input_hides_tool_commands() -> None:
    completer = AgentCompleter(agents=["agent1"], is_human_input=True)

    assert "tool" not in completer.commands
    assert "tools" not in completer.commands


def test_complete_history_files_finds_json_and_md(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Test that _complete_history_files finds .json and .md files."""
    # Create test files
    (tmp_path / "history.json").touch()
    (tmp_path / "history_upper.JSON").touch()
    (tmp_path / "notes.md").touch()
    (tmp_path / "notes_upper.MD").touch()
    (tmp_path / "other.txt").touch()
    (tmp_path / "data.py").touch()

    completer = AgentCompleter(agents=["agent1"])

    # Change to temp directory
    monkeypatch.chdir(tmp_path)

    completions = list(completer._complete_history_files(""))
    names = [c.text for c in completions]

    # Should find .json and .md files, not .txt or .py
    assert "history.json" in names
    assert "history_upper.JSON" in names
    assert "notes.md" in names
    assert "notes_upper.MD" in names
    assert "other.txt" not in names
    assert "data.py" not in names


def test_complete_history_files_includes_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Test that directories are included in completions for navigation."""
    # Create a subdirectory
    subdir = tmp_path / "subdir"
    subdir.mkdir()
    (subdir / "nested.json").touch()

    completer = AgentCompleter(agents=["agent1"])

    monkeypatch.chdir(tmp_path)

    completions = list(completer._complete_history_files(""))
    names = [c.text for c in completions]

    # Should include directory with trailing slash
    assert "subdir/" in names


def test_configured_mcp_server_target_uses_provider_base_url_only_for_provider_servers() -> None:
    completer = AgentCompleter(agents=["agent1"])

    provider_target = completer._configured_mcp_server_target(
        {
            "management": "provider",
            "url": "https://example.com/api/mcp",
        }
    )
    client_target = completer._configured_mcp_server_target(
        {
            "management": "client",
            "url": "https://example.com/api/mcp",
        }
    )

    assert provider_target == "https://example.com/api"
    assert client_target == "https://example.com/api/mcp"


def test_configured_mcp_server_target_formats_typed_stdio_settings() -> None:
    completer = AgentCompleter(agents=["agent1"])

    target = completer._configured_mcp_server_target(
        MCPServerSettings(
            name="docs",
            transport="stdio",
            command="demo-server",
            args=["--root", "My Folder"],
        )
    )

    assert target == "demo-server --root 'My Folder'"


def test_configured_mcp_server_target_formats_dict_stdio_settings() -> None:
    completer = AgentCompleter(agents=["agent1"])

    target = completer._configured_mcp_server_target(
        {"command": "demo-server", "args": ["--root", "My Folder"]}
    )

    assert target == "demo-server --root 'My Folder'"


def test_configured_mcp_server_target_ignores_unshaped_object() -> None:
    completer = AgentCompleter(agents=["agent1"])

    assert completer._configured_mcp_server_target(object()) is None


def test_complete_history_files_filters_by_prefix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Test that completions are filtered by prefix."""
    (tmp_path / "history.json").touch()
    (tmp_path / "other.md").touch()

    completer = AgentCompleter(agents=["agent1"])

    monkeypatch.chdir(tmp_path)

    completions = list(completer._complete_history_files("his"))
    names = [c.text for c in completions]

    assert "history.json" in names
    assert "other.md" not in names


def test_complete_history_files_handles_subdirectory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Test completion works in subdirectories."""
    subdir = tmp_path / "data"
    subdir.mkdir()
    (subdir / "history.json").touch()
    (subdir / "notes.md").touch()

    completer = AgentCompleter(agents=["agent1"])

    monkeypatch.chdir(tmp_path)

    completions = list(completer._complete_history_files("data/"))
    names = [c.text for c in completions]

    assert "data/history.json" in names
    assert "data/notes.md" in names


def test_get_completions_for_history_load_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Test get_completions provides file completions after /history load."""
    (tmp_path / "test.json").touch()

    monkeypatch.chdir(tmp_path)

    # Simulate typing "/history load "
    completions = _complete("/history load ")
    names = [c.text for c in completions]

    assert "test.json" in names


def test_get_completions_for_prompt_load_command_uses_prompt_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "prompt.txt").touch()
    (tmp_path / "prompt.json").touch()
    (tmp_path / "prompt_upper.JSON").touch()
    (tmp_path / "script.py").touch()

    monkeypatch.chdir(tmp_path)

    completions = _complete("/prompt load ")
    names = [c.text for c in completions]
    metadata = {c.text: str(c.display_meta) for c in completions}

    assert "prompt.txt" in names
    assert "prompt.json" in names
    assert "prompt_upper.JSON" in names
    assert "script.py" in names
    assert "Prompt template" in metadata["prompt.txt"]
    assert "JSON prompt" in metadata["prompt.json"]
    assert "JSON prompt" in metadata["prompt_upper.JSON"]


def test_get_completions_for_prompt_command_subcommands() -> None:

    completions = _complete("/prompt lo")

    assert [completion.text for completion in completions] == ["load"]


def test_get_completions_for_agent_tool_actions() -> None:
    completer = AgentCompleter(agents=["agent1", "reviewer"])

    completions = _complete("/agent tool ", completer)
    names = [completion.text for completion in completions]

    assert names == ["add", "remove"]


def test_get_completions_for_shell_path_prefix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Ensure shell completions treat path-like tokens as paths."""
    (tmp_path / "script.sh").touch()
    subdir = tmp_path / "data"
    subdir.mkdir()

    completer = AgentCompleter(agents=["agent1"])

    monkeypatch.chdir(tmp_path)

    doc = Document("!./", cursor_position=len("!./"))
    event = CompleteEvent(completion_requested=True)
    completions = list(completer.get_completions(doc, event))
    names = [c.text for c in completions]

    assert "./script.sh" in names
    assert "./data/" in names


def test_get_completions_for_shell_path_prefix_with_current_dir_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Ensure ./ prefix is preserved when completing in the current directory."""
    (tmp_path / "script.sh").touch()

    completer = AgentCompleter(agents=["agent1"])

    monkeypatch.chdir(tmp_path)

    doc = Document("!./s", cursor_position=len("!./s"))
    event = CompleteEvent(completion_requested=True)
    completions = list(completer.get_completions(doc, event))
    names = [c.text for c in completions]

    assert "./script.sh" in names


def test_get_completions_for_shell_path_prefix_quotes_spaces() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        (Path(tmpdir) / "two words.sh").touch()

        completer = AgentCompleter(agents=["agent1"])
        original_cwd = os.getcwd()
        try:
            os.chdir(tmpdir)
            doc = Document("!./two", cursor_position=len("!./two"))
            event = CompleteEvent(completion_requested=True)
            completions = list(completer.get_completions(doc, event))
        finally:
            os.chdir(original_cwd)

    names = [completion.text for completion in completions]
    assert "'./two words.sh'" in names


def test_get_completions_for_shell_path_uses_current_unquoted_token() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        (Path(tmpdir) / "two words.sh").touch()

        completer = AgentCompleter(agents=["agent1"])
        original_cwd = os.getcwd()
        try:
            os.chdir(tmpdir)
            doc = Document(
                '!echo "hello world" ./two', cursor_position=len('!echo "hello world" ./two')
            )
            event = CompleteEvent(completion_requested=True)
            completions = list(completer.get_completions(doc, event))
        finally:
            os.chdir(original_cwd)

    names = [completion.text for completion in completions]
    assert "'./two words.sh'" in names


def test_get_completions_for_history_subcommands():
    """Test get_completions suggests /history subcommands."""

    completions = _complete("/history ")
    names = [c.text for c in completions]

    assert "list" in names
    assert "detail" in names
    assert "review" in names
    assert "show" in names
    assert "save" in names
    assert "load" in names
    assert "webclear" not in names


def test_get_completions_for_history_detail_turns_not_limited_to_summary_window() -> None:
    completer = AgentCompleter(
        agents=["agent1"],
        current_agent="agent1",
        agent_provider=cast("AgentApp", _ProviderStub(_HistoryAgentStub(turn_count=14))),
    )

    completions = _complete("/history detail ", completer)
    names = [completion.text for completion in completions]

    assert len(names) == 14
    assert "14" in names
    assert "1" in names
    turn_14 = next(completion for completion in completions if completion.text == "14")
    assert turn_14.display_meta_text == "user turn 14"


@pytest.mark.parametrize(
    ("llm_attrs", "expected_present"),
    [
        pytest.param({"web_tools_enabled": (True, False)}, True, id="web-tools-enabled"),
        pytest.param({"web_search_enabled": True}, True, id="web-search-enabled-bool"),
        pytest.param({}, False, id="missing-web-tool-attrs"),
        pytest.param(
            {"web_search_enabled": False, "web_tools_enabled": (False, True)},
            True,
            id="web-fetch-only-enabled",
        ),
    ],
)
def test_get_completions_for_history_webclear_visibility(
    llm_attrs: dict[str, Any],
    expected_present: bool,
) -> None:
    names = _complete_names("/history ", _capability_completer(**llm_attrs))
    assert ("webclear" in names) is expected_present


@pytest.mark.parametrize(
    ("llm_attrs", "prompt_text", "expected_exact", "expected_present", "expected_absent"),
    [
        pytest.param(
            {
                "service_tier_supported": True,
                "available_service_tiers": ("fast", "flex"),
                "task_budget_supported": True,
                "web_search_supported": True,
                "web_fetch_supported": False,
            },
            "/model ",
            None,
            ("reasoning", "task_budget", "fast", "web_search"),
            ("web_fetch",),
            id="subcommands-web-search-supported",
        ),
        pytest.param(
            {
                "text_verbosity_spec": TextVerbositySpec(
                    allowed=("low", "medium", "high"), default="medium"
                )
            },
            "/model Verb",
            ["verbosity"],
            (),
            (),
            id="subcommands-case-insensitive",
        ),
        pytest.param(
            {"web_search_supported": True, "web_fetch_supported": True},
            "/model ",
            None,
            ("web_search", "web_fetch"),
            (),
            id="subcommands-web-fetch-supported",
        ),
        pytest.param(
            {"service_tier_supported": True, "available_service_tiers": ("fast", "flex")},
            "/model fast ",
            None,
            ("on", "off", "flex", "status"),
            (),
            id="fast-values-all",
        ),
        pytest.param(
            {"service_tier_supported": True, "available_service_tiers": ("flex",)},
            "/model fast ",
            ["off", "flex", "status"],
            (),
            (),
            id="fast-values-flex-only",
        ),
        pytest.param(
            {"task_budget_supported": True},
            "/model task_budget ",
            ["off", "20k", "64k", "128k", "256k"],
            (),
            (),
            id="task-budget-values",
        ),
        pytest.param(
            {
                "text_verbosity_spec": TextVerbositySpec(
                    allowed=("low", "medium", "high"), default="medium"
                )
            },
            "/model verbosity L",
            ["low"],
            (),
            (),
            id="values-case-insensitive",
        ),
        pytest.param(
            {"service_tier_supported": True, "available_service_tiers": ("fast",)},
            "/model fast ",
            ["on", "off", "status"],
            (),
            (),
            id="fast-values-omit-flex",
        ),
        pytest.param(
            {"web_search_supported": True},
            "/model web_search ",
            None,
            ("on", "off", "default"),
            (),
            id="web-search-values",
        ),
        pytest.param(
            {"web_search_supported": True, "web_fetch_supported": False},
            "/model web_fetch ",
            [],
            (),
            (),
            id="web-fetch-omits-unsupported",
        ),
    ],
)
def test_get_completions_for_model_capabilities(
    llm_attrs: dict[str, Any],
    prompt_text: str,
    expected_exact: list[str] | None,
    expected_present: tuple[str, ...],
    expected_absent: tuple[str, ...],
) -> None:
    names = _complete_names(prompt_text, _capability_completer(**llm_attrs))
    if expected_exact is not None:
        assert names == expected_exact
    for item in expected_present:
        assert item in names
    for item in expected_absent:
        assert item not in names


def test_get_completions_for_model_supported_value_settings_are_visible() -> None:
    completer = _capability_completer(
        reasoning_effort_spec=ReasoningEffortSpec(
            kind="effort",
            allowed_efforts=["low", "medium", "high"],
            allow_auto=True,
            allow_toggle_disable=True,
            default=ReasoningEffortSetting(kind="effort", value="auto"),
        ),
        text_verbosity_spec=TextVerbositySpec(allowed=("low", "medium", "high"), default="medium"),
        task_budget_supported=True,
        service_tier_supported=True,
        available_service_tiers=("fast", "flex"),
        web_search_supported=True,
        x_search_supported=True,
        web_fetch_supported=True,
    )
    subcommands = set(_complete_names("/model ", completer))
    value_settings = {
        "reasoning",
        "verbosity",
        "task_budget",
        "fast",
        "web_search",
        "x_search",
        "web_fetch",
    }
    assert value_settings <= subcommands
    for setting in value_settings:
        assert _complete(f"/model {setting} ", completer), setting


def test_get_completions_for_session_pin(tmp_path: Path, settings_override: Any) -> None:
    home = tmp_path / "env"
    settings_override({"home": str(home)}, reset_session_mgr=True)
    manager = SessionManager(home_override=home)
    manager.create_session()

    completer = AgentCompleter(agents=["agent1"], session_manager=manager)
    completions = _complete("/session pin ", completer)
    displays = [str(c.display_text) for c in completions]

    assert "<title>" in displays
    assert '"Important thread"' in displays

    completions = _complete("/session pin Sprint", completer)
    assert completions == []


def test_session_prefix_completion_handlers_cover_expected_prefixes() -> None:
    assert tuple(
        prefix for prefix, _handler in completion_sources._SESSION_PREFIX_COMPLETION_HANDLERS
    ) == (
        "/resume ",
        "/session resume ",
        "/session delete ",
        "/session clear ",
        "/session pin ",
        "/session export ",
    )


def test_history_prefix_completion_handlers_cover_argument_prefixes() -> None:
    assert tuple(
        prefix for prefix, _handler in completion_sources._HISTORY_PREFIX_COMPLETION_HANDLERS
    ) == (
        "/history load ",
        "/history rewind ",
        "/history detail ",
        "/history review ",
        "/history clear ",
        "/history webclear ",
    )


def test_get_completions_for_session_export(tmp_path: Path, settings_override: Any) -> None:
    home = tmp_path / "env"
    settings_override({"home": str(home)}, reset_session_mgr=True)
    manager = SessionManager(home_override=home)
    session = manager.create_session()
    (session.directory / "history_agent.json").write_text("[]", encoding="utf-8")

    completer = AgentCompleter(agents=["agent1"], session_manager=manager)
    completions = _complete("/session export ", completer)
    names = [c.text for c in completions]

    assert "latest" in names
    assert session.session_id in names


def test_get_completions_for_session_export_options() -> None:
    completer = AgentCompleter(agents=["agent1"])
    doc = Document(
        "/session export latest --",
        cursor_position=len("/session export latest --"),
    )
    completions = list(completer.get_completions(doc, None))
    names = [c.text for c in completions]

    assert "--output" in names
    assert "--privacy-filter-device" in names
    assert "--privacy-filter-variant" in names
    assert "--privacy-filter-quant" in names

    alias_names = _complete_names("/session export latest -", completer)
    assert "-o" in alias_names


def test_get_completions_for_session_export_privacy_filter_values() -> None:
    completer = AgentCompleter(agents=["agent1"])

    device_names = _complete_names("/session export latest --privacy-filter-device c", completer)

    variant_names = _complete_names("/session export latest --privacy-filter-variant q", completer)

    assert device_names == ["cpu", "cuda"]
    assert variant_names == ["q4", "q4f16", "q8"]


def test_no_home_session_completion_does_not_create_session_storage(
    tmp_path: Path, settings_override: Any
) -> None:
    home = tmp_path / "env"
    settings_override({"home": str(home)}, reset_session_mgr=True)
    completer = AgentCompleter(agents=["agent1"], no_home_mode=True)
    completions = _complete("/resume ", completer)

    assert completions == []
    assert not (home / "sessions").exists()


def test_live_resume_prefill_without_session_manager(settings_override: Any) -> None:
    settings_override({"session_history": False}, reset_session_mgr=True)
    completer = AgentCompleter(agents=["agent1"], live_mode=True)
    assert _complete("/resume 261201-1313-aa13", completer) == []


def test_session_completion_uses_shared_title_extraction(
    tmp_path: Path, settings_override: Any
) -> None:
    home = tmp_path / "env"
    settings_override({"home": str(home)}, reset_session_mgr=True)
    manager = SessionManager(home_override=home)
    session = manager.create_session(
        metadata={
            "title": {"text": "structured"},
            "label": ["not displayable"],
            "first_user_preview": " Actual prompt ",
        }
    )

    completer = AgentCompleter(agents=["agent1"], session_manager=manager)
    completions = list(completer._complete_session_ids(""))

    completion = next(item for item in completions if item.text == session.session_id)
    assert "Actual prompt" in completion.display_meta_text
    assert "structured" not in completion.display_meta_text
    assert "not displayable" not in completion.display_meta_text


def test_rename_alias_is_completed() -> None:
    completer = AgentCompleter(agents=["agent1"])

    completions = _complete("/ren", completer)

    assert [(item.text, item.display_meta_text) for item in completions] == [
        ("rename", "Set the current session title")
    ]


def test_session_resume_completion_excludes_current_session(
    tmp_path: Path, settings_override: Any
) -> None:
    home = tmp_path / "env"
    settings_override({"home": str(home)}, reset_session_mgr=True)
    manager = SessionManager(home_override=home)
    previous = manager.create_session(metadata={"title": "Previous"})
    current = manager.create_session(metadata={"title": "Current"})

    completer = AgentCompleter(agents=["agent1"], session_manager=manager)
    resume_names = _complete_names("/session resume ", completer)

    export_names = _complete_names("/session export ", completer)

    assert previous.session_id in resume_names
    assert current.session_id not in resume_names
    assert current.session_id in export_names


def test_session_resume_completion_preserves_long_title_for_wide_terminals(
    tmp_path: Path, settings_override: Any
) -> None:
    home = tmp_path / "env"
    settings_override({"home": str(home)}, reset_session_mgr=True)
    manager = SessionManager(home_override=home)
    long_title = (
        "our goal is two-fold. first some context: 1) this is moon-landing, "
        "the hugging face application repository"
    )
    target = manager.create_session(metadata={"title": long_title})
    manager.create_session(metadata={"title": "current"})

    completer = AgentCompleter(agents=["agent1"], session_manager=manager)
    completions = list(completer._complete_session_ids("", include_current=False))
    item = next(c for c in completions if c.text == target.session_id)
    assert long_title in item.display_meta_text


def _write_skill(skill_root: Path, name: str) -> None:
    skill_dir = skill_root / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_file = skill_dir / "SKILL.md"
    skill_file.write_text(
        "---\nname: {name}\ndescription: Test skill\n---\n".format(name=name),
        encoding="utf-8",
    )


def _mark_skill_managed(skill_root: Path, name: str) -> None:
    skill_dir = skill_root / name
    write_installed_skill_source(
        skill_dir,
        InstalledSkillSource(
            schema_version=1,
            installed_via="marketplace",
            source_origin="remote",
            repo_url="https://github.com/example/skills",
            repo_ref="main",
            repo_path=f"skills/{name}",
            source_url="https://raw.githubusercontent.com/example/skills/main/marketplace.json",
            installed_commit="abcdef1234567890",
            installed_path_oid="def456",
            installed_revision="abcdef1234567890",
            installed_at="2026-02-15T00:00:00Z",
            content_fingerprint=_VALID_SHA256_FINGERPRINT,
        ),
    )


def _write_card_pack(card_pack_root: Path, name: str) -> None:
    pack_dir = card_pack_root / name
    pack_dir.mkdir(parents=True, exist_ok=True)
    (pack_dir / "card-pack.yaml").write_text(
        "schema_version: 1\n"
        f"name: {name}\n"
        "kind: card\n"
        "install:\n"
        f"  agent_cards: ['agent-cards/{name}.md']\n"
        "  tool_cards: []\n"
        "  files: []\n",
        encoding="utf-8",
    )


def _mark_card_pack_managed(card_pack_root: Path, name: str) -> None:
    pack_dir = card_pack_root / name
    write_installed_card_pack_source(
        pack_dir,
        InstalledCardPackSource(
            schema_version=1,
            installed_via="marketplace",
            source_origin="remote",
            name=name,
            kind="card",
            repo_url="https://github.com/example/card-packs",
            repo_ref="main",
            repo_path=f"packs/{name}",
            source_url="https://raw.githubusercontent.com/example/card-packs/main/marketplace.json",
            installed_commit="abcdef1234567890",
            installed_path_oid="def456",
            installed_revision="abcdef1234567890",
            installed_at="2026-02-15T00:00:00Z",
            content_fingerprint=_VALID_SHA256_FINGERPRINT,
            installed_files=(),
        ),
    )


def _write_plugin(plugin_root: Path, name: str) -> None:
    plugin_dir = plugin_root / name
    plugin_dir.mkdir(parents=True, exist_ok=True)
    (plugin_dir / "plugin.yaml").write_text(
        f"schema_version: 1\nname: {name}\ndescription: Test plugin\ncommands: {{}}\n",
        encoding="utf-8",
    )


def _mark_plugin_managed(plugin_root: Path, name: str) -> None:
    plugin_dir = plugin_root / name
    write_installed_plugin_source(
        plugin_dir,
        InstalledPluginSource(
            schema_version=1,
            installed_via="marketplace",
            source_origin="remote",
            repo_url="https://github.com/example/plugins",
            repo_ref="main",
            repo_path=f"plugins/{name}",
            source_url="https://raw.githubusercontent.com/example/plugins/main/marketplace.json",
            installed_commit="abcdef1234567890",
            installed_path_oid="def456",
            installed_revision="abcdef1234567890",
            installed_at="2026-02-15T00:00:00Z",
            content_fingerprint=_VALID_SHA256_FINGERPRINT,
        ),
    )


def test_get_completions_for_skills_subcommands():
    """Test get_completions suggests /skills subcommands."""

    completions = _complete("/skills ")
    names = [c.text for c in completions]

    assert names == list(command_action_names("skills"))
    assert "list" in names
    assert "add" in names
    assert "remove" in names
    assert "update" in names
    assert "registry" in names


def test_get_completions_for_packs_subcommands() -> None:

    completions = _complete("/packs ")
    names = [c.text for c in completions]

    assert names == list(command_action_names("packs"))
    assert "list" in names
    assert "add" in names
    assert "remove" in names
    assert "update" in names
    assert "publish" in names
    assert "registry" in names


def _assert_completion_action_tokens(
    command_name: str,
    action_name: str,
    action_tokens: frozenset[str],
) -> None:
    assert action_tokens == frozenset(command_action_tokens(command_name, action_name))


def test_marketplace_completion_action_sets_use_catalog_tokens() -> None:
    _assert_completion_action_tokens("skills", "add", completion_sources._SKILLS_ADD_ACTIONS)
    _assert_completion_action_tokens("skills", "remove", completion_sources._SKILLS_REMOVE_ACTIONS)
    _assert_completion_action_tokens("skills", "update", completion_sources._SKILLS_UPDATE_ACTIONS)
    _assert_completion_action_tokens(
        "skills",
        "registry",
        completion_sources._SKILLS_REGISTRY_ACTIONS,
    )
    _assert_completion_action_tokens("skills", "search", completion_sources._SKILLS_SEARCH_ACTIONS)

    _assert_completion_action_tokens("packs", "add", completion_sources._CARDS_ADD_ACTIONS)
    _assert_completion_action_tokens("packs", "remove", completion_sources._CARDS_REMOVE_ACTIONS)
    _assert_completion_action_tokens("packs", "update", completion_sources._CARDS_UPDATE_ACTIONS)
    _assert_completion_action_tokens(
        "packs", "registry", completion_sources._CARDS_REGISTRY_ACTIONS
    )
    _assert_completion_action_tokens("packs", "readme", completion_sources._CARDS_README_ACTIONS)
    _assert_completion_action_tokens("packs", "publish", completion_sources._CARDS_PUBLISH_ACTIONS)

    _assert_completion_action_tokens("plugins", "add", completion_sources._PLUGINS_ADD_ACTIONS)
    _assert_completion_action_tokens(
        "plugins",
        "remove",
        completion_sources._PLUGINS_REMOVE_ACTIONS,
    )
    _assert_completion_action_tokens(
        "plugins",
        "update",
        completion_sources._PLUGINS_UPDATE_ACTIONS,
    )
    _assert_completion_action_tokens(
        "plugins",
        "registry",
        completion_sources._PLUGINS_REGISTRY_ACTIONS,
    )

    assert "publish" in completion_sources._CARDS_PUBLISH_ACTIONS


def _completion_dispatch_tokens(
    dispatch: completion_sources.MarketplaceCompletionDispatch,
) -> frozenset[str]:
    return frozenset(token for action_tokens, _handler in dispatch for token in action_tokens)


def test_marketplace_completion_dispatch_tables_cover_argument_actions() -> None:
    assert completion_sources._SKILLS_COMPLETION_DISPATCH
    assert _completion_dispatch_tokens(completion_sources._SKILLS_COMPLETION_DISPATCH) == frozenset(
        token
        for action in ("add", "available", "search", "remove", "update", "registry")
        for token in command_action_tokens("skills", action)
    )

    assert completion_sources._CARDS_COMPLETION_DISPATCH
    assert _completion_dispatch_tokens(completion_sources._CARDS_COMPLETION_DISPATCH) == frozenset(
        token
        for action in ("add", "remove", "readme", "update", "registry", "publish")
        for token in command_action_tokens("packs", action)
    )

    assert completion_sources._PLUGINS_COMPLETION_DISPATCH
    assert _completion_dispatch_tokens(
        completion_sources._PLUGINS_COMPLETION_DISPATCH
    ) == frozenset(
        token
        for action in ("add", "remove", "update", "registry")
        for token in command_action_tokens("plugins", action)
    )


def test_get_completions_for_plugins_subcommands() -> None:

    completions = _complete("/plugins ")
    names = [c.text for c in completions]

    assert names == list(command_action_names("plugins"))
    assert "list" in names
    assert "available" in names
    assert "add" in names
    assert "remove" in names
    assert "update" in names
    assert "registry" in names


@pytest.mark.parametrize(
    ("command_text", "expected_alias"),
    [
        ("/skills m", "marketplace"),
        ("/packs sho", "show"),
        ("/plugins b", "browse"),
    ],
)
def test_catalogued_command_aliases_complete_from_prefix(
    command_text: str,
    expected_alias: str,
) -> None:
    completer = AgentCompleter(agents=["agent1"])

    completions = list(
        completer.get_completions(
            Document(command_text, cursor_position=len(command_text)),
            None,
        )
    )
    metadata = {completion.text: completion.display_meta_text for completion in completions}

    assert expected_alias in metadata
    assert metadata[expected_alias].startswith("alias for ")


@pytest.mark.parametrize(
    ("command_text", "expected_options"),
    [
        ("/skills add --", {"--registry", "--skills-dir"}),
        ("/packs add --", {"--registry", "--force"}),
        ("/plugins add --", {"--global", "--project", "--registry"}),
    ],
)
def test_marketplace_add_completions_use_catalogued_options(
    command_text: str,
    expected_options: set[str],
) -> None:
    completer = AgentCompleter(agents=["agent1"])

    completions = list(
        completer.get_completions(
            Document(command_text, cursor_position=len(command_text)),
            None,
        )
    )
    names = {completion.text for completion in completions}

    assert expected_options <= names


@pytest.mark.parametrize(
    ("command_name", "action_name"),
    [
        ("skills", "update"),
        ("packs", "update"),
        ("plugins", "update"),
        ("packs", "publish"),
    ],
)
def test_managed_command_completions_use_catalogued_options(
    command_name: str,
    action_name: str,
) -> None:
    action_spec = get_command_action_spec(command_name, action_name)
    assert action_spec is not None
    expected_long_options = {
        option_name
        for option in action_spec.options
        for option_name in (option.name, *option.aliases)
        if option_name.startswith("--")
    }
    expected_short_options = {
        option_name
        for option in action_spec.options
        for option_name in option.aliases
        if option_name.startswith("-") and not option_name.startswith("--")
    }
    completer = AgentCompleter(agents=["agent1"])

    command_text = f"/{command_name} {action_name} --"
    completions = list(
        completer.get_completions(
            Document(command_text, cursor_position=len(command_text)),
            None,
        )
    )
    names = {completion.text for completion in completions}

    assert expected_long_options <= names

    if expected_short_options:
        command_text = f"/{command_name} {action_name} -"
        completions = list(
            completer.get_completions(
                Document(command_text, cursor_position=len(command_text)),
                None,
            )
        )
        names = {completion.text for completion in completions}

        assert expected_short_options <= names


@pytest.mark.parametrize(
    ("command_text", "expected"),
    [
        ("/process ", {"list", "history", "attach", "terminate"}),
        ("/processes ", {"list", "history", "attach", "terminate"}),
        ("/process li", {"list"}),
        ("/process at", {"attach"}),
    ],
)
def test_process_command_completions(command_text: str, expected: set[str]) -> None:
    completer = AgentCompleter(agents=["agent1"])

    completions = list(
        completer.get_completions(
            Document(command_text, cursor_position=len(command_text)),
            None,
        )
    )

    assert {completion.text for completion in completions} == expected


def test_command_completion_descriptions_avoid_parenthetical_plurals() -> None:
    completer = AgentCompleter(agents=["agent1"])

    assert all(
        description is None or "(s)" not in description
        for description in completer.commands.values()
    )


def test_catalogued_command_completion_descriptions_use_catalog_actions() -> None:
    completer = AgentCompleter(agents=["agent1"])

    for command_name in (
        "model",
        "check",
        "skills",
        "packs",
        "plugins",
        "events",
        "agent",
        "subagents",
        "card",
    ):
        spec = get_command_spec(command_name)
        assert spec is not None
        description = completer.commands[command_name]
        assert description is not None
        prefix = f"{spec.summary} ("
        assert description.startswith(prefix)
        examples = description.removeprefix(prefix).removesuffix(")").split(", ")
        assert examples[0] == f"/{command_name}"
        assert len(examples) == len(set(examples))
        assert set(spec.examples).issubset(examples)
        if not spec.examples:
            assert all(
                f"/{command_name} {action}" in examples
                for action in command_action_names(command_name)
            )


def test_get_completions_for_subagents_actions() -> None:
    completer = AgentCompleter(agents=["agent1"])
    doc = Document("/subagents ", cursor_position=len("/subagents "))

    names = [completion.text for completion in completer.get_completions(doc, None)]

    assert names == ["list", "status", "on", "off", "toggle", "help"]


def test_top_level_completion_includes_canonical_model_and_check() -> None:
    completer = AgentCompleter(agents=["agent1"])

    completions = list(
        completer.get_completions(
            Document("/mo", cursor_position=len("/mo")),
            None,
        )
    )
    names = [completion.text for completion in completions]
    assert "model" in names
    assert "models" not in names

    completions = list(
        completer.get_completions(
            Document("/ch", cursor_position=len("/ch")),
            None,
        )
    )
    names = [completion.text for completion in completions]
    assert "check" in names

    completions = list(
        completer.get_completions(
            Document("/co", cursor_position=len("/co")),
            None,
        )
    )
    names = [completion.text for completion in completions]
    assert "commands" in names

    completions = list(
        completer.get_completions(
            Document("/en", cursor_position=len("/en")),
            None,
        )
    )
    names = [completion.text for completion in completions]
    assert "environment" in names


def test_get_completions_for_model_subcommands() -> None:
    completer = AgentCompleter(agents=["agent1"])

    completions = _complete("/model ", completer)
    names = [c.text for c in completions]

    assert "doctor" in names
    assert "references" in names
    assert "catalog" in names
    assert "switch" in names
    switch_completion = next(
        completion for completion in completions if completion.text == "switch"
    )
    model_spec = get_command_spec("model")
    assert model_spec is not None
    expected_meta = next(action.help for action in model_spec.actions if action.action == "switch")
    assert switch_completion.display_meta_text == expected_meta

    completions = _complete("/model references ", completer)
    names = [c.text for c in completions]
    assert "list" in names
    assert "set" in names
    assert "unset" in names


def test_removed_models_command_has_no_subcommand_completions() -> None:

    completions = _complete("/models ")
    names = [c.text for c in completions]

    assert names == []


def test_get_completions_for_model_command_include_help_aliases() -> None:

    text = "/model -"
    completions = _complete(text)
    names = [completion.text for completion in completions]

    assert "-h" in names
    assert "--help" in names


def test_get_completions_for_model_catalog_provider_and_flag() -> None:
    completer = AgentCompleter(agents=["agent1"])

    completions = _complete("/model catalog a", completer)
    names = [c.text for c in completions]
    assert "anthropic" in names

    doc = Document(
        "/model catalog anthropic --", cursor_position=len("/model catalog anthropic --")
    )
    completions = list(completer.get_completions(doc, None))
    names = [c.text for c in completions]
    assert "--all" in names


def test_get_completions_for_model_references_flags_and_target_values() -> None:
    completer = AgentCompleter(agents=["agent1"])

    doc = Document(
        "/model references set $system.fast claude-haiku-4-5 --",
        cursor_position=len("/model references set $system.fast claude-haiku-4-5 --"),
    )
    completions = list(completer.get_completions(doc, None))
    names = [c.text for c in completions]
    assert "--dry-run" in names
    assert "--target" in names

    doc = Document(
        "/model references unset $system.fast --target ",
        cursor_position=len("/model references unset $system.fast --target "),
    )
    completions = list(completer.get_completions(doc, None))
    names = [c.text for c in completions]
    assert "env" in names
    assert "project" in names

    doc = Document(
        "/model references unset $system.fast --target P",
        cursor_position=len("/model references unset $system.fast --target P"),
    )
    completions = list(completer.get_completions(doc, None))
    names = [c.text for c in completions]
    assert names == ["project"]


@pytest.mark.parametrize(
    "text",
    [
        "/model references set $system.fast claude-haiku-4-5 --target env --",
        "/model references set $system.fast claude-haiku-4-5 --target=env --",
    ],
)
def test_get_completions_for_model_references_suppresses_duplicate_target_flag(
    text: str,
) -> None:

    completions = _complete(text)
    names = [c.text for c in completions]

    assert "--dry-run" in names
    assert "--target" not in names


def test_get_completions_for_mcp_subcommands() -> None:
    completer = AgentCompleter(agents=["agent1"])

    completions = _complete("/mcp ", completer)
    names = [c.text for c in completions]

    assert names == list(MCP_TOP_LEVEL_ACTION_DESCRIPTIONS)

    uppercase_doc = Document("/MCP ", cursor_position=len("/MCP "))
    uppercase_completions = list(completer.get_completions(uppercase_doc, None))
    uppercase_names = [c.text for c in uppercase_completions]

    assert "connect" in uppercase_names


def test_mcp_cache_completes_controls_modes_and_attached_servers() -> None:
    completer = AgentCompleter(
        agents=["agent1"],
        current_agent="agent1",
        agent_provider=cast("AgentApp", _ProviderStub(_McpAgentStub(["docs"]))),
    )
    assert {c.text for c in _complete("/mcp cache ", completer)} == {"refresh", "clear", "mode"}
    assert [c.text for c in _complete("/mcp cache mode t", completer)] == ["ttl"]
    assert [c.text for c in _complete("/mcp cache clear d", completer)] == ["docs"]


def test_get_completions_for_mcp_disconnect_servers() -> None:
    provider = _ProviderStub(_McpAgentStub(["local", "docs"]))
    completer = AgentCompleter(
        agents=["agent1"],
        current_agent="agent1",
        agent_provider=cast("AgentApp", provider),
    )

    completions = _complete("/mcp disconnect d", completer)
    names = [c.text for c in completions]

    assert "docs" in names


def test_get_completions_for_mcp_reconnect_servers() -> None:
    provider = _ProviderStub(_McpAgentStub(["local", "docs"]))
    completer = AgentCompleter(
        agents=["agent1"],
        current_agent="agent1",
        agent_provider=cast("AgentApp", provider),
    )

    completions = _complete("/mcp reconnect d", completer)
    names = [c.text for c in completions]

    assert "docs" in names


def test_get_completions_for_mcp_connect_flags() -> None:
    completer = AgentCompleter(agents=["agent1"])

    doc = Document(
        "/mcp connect npx demo-server --re",
        cursor_position=len("/mcp connect npx demo-server --re"),
    )
    completions = list(completer.get_completions(doc, None))
    names = [c.text for c in completions]

    assert "--reconnect" in names


def test_get_completions_for_mcp_connect_flags_include_parser_aliases() -> None:
    completer = AgentCompleter(agents=["agent1"])

    doc = Document(
        "/mcp connect npx demo-server ", cursor_position=len("/mcp connect npx demo-server ")
    )
    completions = list(completer.get_completions(doc, None))
    names = [c.text for c in completions]

    assert "-n" in names


def test_get_completions_for_mcp_connect_hides_flags_before_target() -> None:

    completions = _complete("/mcp connect --re")

    assert completions == []


def test_mcp_connect_context_tracks_flag_values_and_targets() -> None:
    context = AgentCompleter._mcp_connect_context("npx demo-server --name ")

    assert context.context == "flag_value"
    assert context.target_count == 2
    assert context.partial == ""


@pytest.mark.parametrize("flag", ["--auth", "--timeout", "--name", "-n"])
def test_mcp_connect_context_waits_for_value_flags(flag: str) -> None:
    context = AgentCompleter._mcp_connect_context(f"npx demo-server {flag} ")

    assert context.context == "flag_value"
    assert context.target_count == 2


@pytest.mark.parametrize("flag", ["--auth=token", "--name=docs", "--timeout=7"])
def test_mcp_connect_context_ignores_inline_value_flags_as_target(flag: str) -> None:
    context = AgentCompleter._mcp_connect_context(f"npx demo-server {flag} --")

    assert context.context == "flag"
    assert context.target_count == 2
    assert context.partial == "--"


def test_get_completions_for_mcp_attach_configured_servers(monkeypatch) -> None:
    monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
    settings = Settings(
        mcp=MCPSettings(
            servers={
                "docs": MCPServerSettings(transport="stdio", command="echo"),
                "local": MCPServerSettings(transport="stdio", command="echo"),
            }
        )
    )
    monkeypatch.setattr(config_module, "_settings", settings)

    completions = _complete("/mcp attach d")
    names = [c.text for c in completions]
    docs_completion = next((c for c in completions if c.text == "docs"), None)

    assert "docs" in names
    assert "--name" not in names
    assert docs_completion is not None
    assert docs_completion.display_meta_text == "echo"


def test_runtime_mcp_servers_does_not_swallow_registry_target_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Aggregator:
        context = SimpleNamespace(
            server_registry=SimpleNamespace(
                registry={
                    "docs": MCPServerSettings(transport="stdio", command="echo"),
                }
            )
        )

        def list_attached_servers(self) -> list[str]:
            return []

        def list_configured_detached_servers(self) -> list[str]:
            return []

    class Agent:
        aggregator = Aggregator()

    def fail_target(_server_config: object) -> str | None:
        raise RuntimeError("target formatting failed")

    monkeypatch.setattr(
        AgentCompleter,
        "_configured_mcp_server_target",
        staticmethod(fail_target),
    )
    completer = AgentCompleter(
        agents=["agent1"],
        current_agent="agent1",
        agent_provider=cast("AgentApp", _ProviderStub(Agent())),
    )

    with pytest.raises(RuntimeError, match="target formatting failed"):
        completer._runtime_mcp_servers()


def test_settings_mcp_servers_does_not_swallow_registry_target_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        mcp=MCPSettings(
            servers={
                "docs": MCPServerSettings(transport="stdio", command="echo"),
            }
        )
    )
    monkeypatch.setattr(config_module, "_settings", settings)

    def fail_target(_server_config: object) -> str | None:
        raise RuntimeError("target formatting failed")

    monkeypatch.setattr(
        AgentCompleter,
        "_configured_mcp_server_target",
        staticmethod(fail_target),
    )

    with pytest.raises(RuntimeError, match="target formatting failed"):
        AgentCompleter(agents=["agent1"])._settings_mcp_servers()


def test_get_completions_for_mcp_attach_configured_url_server_shows_url(monkeypatch) -> None:
    monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
    settings = Settings(
        mcp=MCPSettings(
            servers={
                "docs": MCPServerSettings(
                    transport="http",
                    url="https://example.test/mcp/docs",
                ),
            }
        )
    )
    monkeypatch.setattr(config_module, "_settings", settings)

    completions = _complete("/mcp attach d")
    docs_completion = next((c for c in completions if c.text == "docs"), None)

    assert docs_completion is not None
    assert docs_completion.display_meta_text == "https://example.test/mcp/docs/mcp"


def test_get_completions_for_mcp_connect_shows_target_hint_first(monkeypatch) -> None:
    monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
    settings = Settings(
        mcp=MCPSettings(
            servers={
                "docs": MCPServerSettings(transport="stdio", command="echo"),
            }
        )
    )
    monkeypatch.setattr(config_module, "_settings", settings)

    completions = _complete("/mcp connect d")

    assert completions
    assert completions[0].display_text == "[url|npx|uvx|stdio]"
    assert completions[0].display_meta_text == "enter url, npx/uvx, or stdio cmd"
    assert all(completion.text != "docs" for completion in completions)


def test_get_completions_for_connect_alias_shows_configured_servers(monkeypatch) -> None:
    monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
    settings = Settings(
        mcp=MCPSettings(
            servers={
                "docs": MCPServerSettings(transport="stdio", command="echo"),
            }
        )
    )
    monkeypatch.setattr(config_module, "_settings", settings)

    completions = _complete("/connect d")

    assert completions
    assert completions[0].display_text == "[url|npx|uvx|stdio]"
    assert completions[0].display_meta_text == "enter url, npx/uvx, or stdio cmd"
    docs_completion = next(
        (completion for completion in completions if completion.text == "docs"),
        None,
    )
    assert docs_completion is not None
    assert docs_completion.display_meta_text == "echo"


def test_get_completions_for_connect_alias_connect_flags() -> None:
    completer = AgentCompleter(agents=["agent1"])

    doc = Document(
        "/connect npx demo-server --re", cursor_position=len("/connect npx demo-server --re")
    )
    completions = list(completer.get_completions(doc, None))
    names = [c.text for c in completions]

    assert "--reconnect" in names


def test_get_completions_for_skills_remove(monkeypatch, tmp_path: Path):
    """Test get_completions suggests local skills for /skills remove."""
    monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
    monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
    skills_root = tmp_path / "skills"
    _write_skill(skills_root, "alpha")
    _write_skill(skills_root, "beta")

    settings = Settings(skills=SkillsSettings(directories=[str(skills_root)]))
    monkeypatch.setattr(config_module, "_settings", settings)

    completions = _complete("/skills remove ")
    names = [c.text for c in completions]
    metadata = {c.text: c.display_meta_text for c in completions}

    assert "alpha" in names
    assert "beta" in names
    assert metadata["alpha"] == "local skill"
    assert metadata["beta"] == "local skill"


def test_get_completions_for_skills_registry(monkeypatch):
    """Test get_completions suggests registry choices for /skills registry."""
    settings = Settings(
        skills=SkillsSettings(
            marketplace_urls=[
                "https://example.com/registry-one.json",
                "https://example.com/registry-two.json",
            ]
        )
    )
    monkeypatch.setattr(config_module, "_settings", settings)

    completions = _complete("/skills registry ")
    names = [c.text for c in completions]

    assert "1" in names
    assert "2" in names


def test_skills_marketplace_alias_does_not_offer_registry_choices(monkeypatch):
    settings = Settings(
        skills=SkillsSettings(
            marketplace_urls=[
                "https://example.com/registry-one.json",
                "https://example.com/registry-two.json",
            ]
        )
    )
    monkeypatch.setattr(config_module, "_settings", settings)

    names = _complete_names("/skills marketplace ")

    assert "1" not in names
    assert "2" not in names


def test_get_completions_for_skills_registry_dedupes_equivalent_active_source() -> None:
    old_settings = get_settings()
    override = old_settings.model_copy(
        update={
            "skills": SkillsSettings(
                marketplace_urls=list(DEFAULT_SKILL_REGISTRIES),
                marketplace_url="https://raw.githubusercontent.com/huggingface/skills/main/marketplace.json",
            )
        }
    )
    update_global_settings(override)
    try:
        completions = _complete("/skills registry ")

        names = [completion.text for completion in completions]
        display_meta = [completion.display_meta_text for completion in completions]

        assert names == ["1", "2", "3"]
        assert display_meta == list(DEFAULT_SKILL_REGISTRIES)
    finally:
        update_global_settings(old_settings)


def test_get_completions_for_skills_registry_supports_file_paths(
    tmp_path: Path,
    monkeypatch,
) -> None:
    marketplace_file = tmp_path / "marketplace.json"
    marketplace_file.write_text("{}", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    old_settings = get_settings()
    override = old_settings.model_copy(
        update={
            "skills": SkillsSettings(
                marketplace_urls=["https://example.com/registry-one.json"],
            )
        }
    )
    update_global_settings(override)
    try:
        completions = _complete("/skills registry mar")

        names = [completion.text for completion in completions]

        assert "marketplace.json" in names
    finally:
        update_global_settings(old_settings)


def test_get_completions_for_skills_registry_includes_mcp_registry() -> None:
    old_settings = get_settings()
    override = old_settings.model_copy(
        update={
            "skills": SkillsSettings(
                marketplace_urls=["https://example.com/registry-one.json"],
            )
        }
    )
    update_global_settings(override)
    try:
        completer = AgentCompleter(
            agents=["agent1"],
            current_agent="agent1",
            agent_provider=cast("AgentApp", _ProviderStub(_McpSkillRegistryAgentStub())),
        )
        completions = _complete("/skills registry ", completer)
        meta_by_text = {completion.text: completion.display_meta_text for completion in completions}

        assert "1" in meta_by_text
        assert meta_by_text["2"] == "mcp-server hf@1.2.3 (2 skills)"
    finally:
        update_global_settings(old_settings)


def test_get_completions_for_skills_registry_completes_mcp_server_name() -> None:
    completer = AgentCompleter(
        agents=["agent1"],
        current_agent="agent1",
        agent_provider=cast("AgentApp", _ProviderStub(_McpSkillRegistryAgentStub())),
    )
    completions = _complete("/skills registry h", completer)
    names = [completion.text for completion in completions]

    assert "hf" in names


def test_get_completions_for_skills_registry_completes_mcp_source_uri() -> None:
    completer = AgentCompleter(
        agents=["agent1"],
        current_agent="agent1",
        agent_provider=cast("AgentApp", _ProviderStub(_McpSkillRegistryAgentStub())),
    )
    completions = _complete("/skills registry mcp://h", completer)
    names = [completion.text for completion in completions]

    assert "mcp://hf" in names


def test_get_completions_for_skills_update_only_managed():
    with tempfile.TemporaryDirectory() as tmpdir:
        skills_root = Path(tmpdir) / "skills"
        _write_skill(skills_root, "alpha")
        _write_skill(skills_root, "beta")
        _write_skill(skills_root, "gamma")
        _mark_skill_managed(skills_root, "beta")
        _mark_skill_managed(skills_root, "gamma")

        old_settings = get_settings()
        override = old_settings.model_copy(
            update={"skills": SkillsSettings(directories=[str(skills_root)])}
        )
        update_global_settings(override)
        try:
            completions = _complete("/skills update ")
            names = [c.text for c in completions]
            metadata = {c.text: c.display_meta_text for c in completions}

            assert "alpha" not in names
            assert "beta" in names
            assert "gamma" in names
            assert metadata["beta"] == "managed skill"
            assert metadata["gamma"] == "managed skill"
            assert "1" not in names
            assert "2" not in names
            assert "3" not in names
        finally:
            update_global_settings(old_settings)


def test_get_completions_for_cards_remove() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        home_root = Path(tmpdir) / ".fast-agent"
        card_pack_root = home_root / "card-packs"
        _write_card_pack(card_pack_root, "alpha")
        _write_card_pack(card_pack_root, "beta")

        old_settings = get_settings()
        override = old_settings.model_copy(
            update={
                "home": str(home_root),
                "cards": CardsSettings(),
            }
        )
        update_global_settings(override)
        try:
            completions = _complete("/packs remove ")
            names = [c.text for c in completions]
            metadata = {c.text: c.display_meta_text for c in completions}

            assert "alpha" in names
            assert "beta" in names
            assert metadata["alpha"] == "local card pack"
            assert metadata["beta"] == "local card pack"
        finally:
            update_global_settings(old_settings)


def test_get_completions_for_cards_registry() -> None:
    old_settings = get_settings()
    override = old_settings.model_copy(
        update={
            "cards": CardsSettings(
                marketplace_urls=[
                    "https://example.com/cards-one.json",
                    "https://example.com/cards-two.json",
                ]
            )
        }
    )
    update_global_settings(override)
    try:
        completions = _complete("/packs registry ")
        names = [c.text for c in completions]

        assert "1" in names
        assert "2" in names
    finally:
        update_global_settings(old_settings)


def test_cards_marketplace_alias_offers_registry_choices() -> None:
    old_settings = get_settings()
    override = old_settings.model_copy(
        update={
            "cards": CardsSettings(
                marketplace_urls=[
                    "https://example.com/cards-one.json",
                    "https://example.com/cards-two.json",
                ]
            )
        }
    )
    update_global_settings(override)
    try:
        names = _complete_names("/packs marketplace ")

        assert "1" in names
        assert "2" in names
    finally:
        update_global_settings(old_settings)


def test_get_completions_for_cards_registry_dedupes_equivalent_active_source() -> None:
    old_settings = get_settings()
    override = old_settings.model_copy(
        update={
            "cards": CardsSettings(
                marketplace_urls=["https://github.com/fast-agent-ai/card-packs"],
                marketplace_url="https://raw.githubusercontent.com/fast-agent-ai/card-packs/main/marketplace.json",
            )
        }
    )
    update_global_settings(override)
    try:
        completions = _complete("/packs registry ")

        names = [completion.text for completion in completions]
        display_meta = [completion.display_meta_text for completion in completions]

        assert names == ["1"]
        assert display_meta == ["https://github.com/fast-agent-ai/card-packs"]
    finally:
        update_global_settings(old_settings)


def test_get_completions_for_cards_update_only_managed() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        home_root = Path(tmpdir) / ".fast-agent"
        card_pack_root = home_root / "card-packs"
        _write_card_pack(card_pack_root, "alpha")
        _write_card_pack(card_pack_root, "beta")
        _write_card_pack(card_pack_root, "gamma")
        _mark_card_pack_managed(card_pack_root, "beta")
        _mark_card_pack_managed(card_pack_root, "gamma")

        old_settings = get_settings()
        override = old_settings.model_copy(update={"home": str(home_root)})
        update_global_settings(override)
        try:
            completions = _complete("/packs update ")
            names = [c.text for c in completions]
            metadata = {c.text: c.display_meta_text for c in completions}

            assert "alpha" not in names
            assert "beta" in names
            assert "gamma" in names
            assert metadata["beta"] == "managed card pack"
            assert metadata["gamma"] == "managed card pack"
            assert "1" not in names
            assert "2" not in names
            assert "3" not in names
        finally:
            update_global_settings(old_settings)


def test_get_completions_for_plugins_remove() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        home_root = Path(tmpdir) / ".fast-agent"
        plugin_root = home_root / "plugins"
        _write_plugin(plugin_root, "alpha")
        _write_plugin(plugin_root, "beta")

        old_settings = get_settings()
        override = old_settings.model_copy(
            update={
                "home": str(home_root),
                "plugins": PluginsSettings(),
            }
        )
        override._fast_agent_global_plugin_home = str(home_root)
        update_global_settings(override)
        try:
            completions = _complete("/plugins remove ")
            names = [c.text for c in completions]
            metadata = {c.text: c.display_meta_text for c in completions}

            assert "alpha" in names
            assert "beta" in names
            assert metadata["alpha"] == "local plugin"
            assert metadata["beta"] == "local plugin"
        finally:
            update_global_settings(old_settings)


def test_get_completions_for_plugins_update_only_managed() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        home_root = Path(tmpdir) / ".fast-agent"
        plugin_root = home_root / "plugins"
        _write_plugin(plugin_root, "alpha")
        _write_plugin(plugin_root, "beta")
        _write_plugin(plugin_root, "gamma")
        _mark_plugin_managed(plugin_root, "beta")
        _mark_plugin_managed(plugin_root, "gamma")

        old_settings = get_settings()
        override = old_settings.model_copy(
            update={
                "home": str(home_root),
                "plugins": PluginsSettings(),
            }
        )
        update_global_settings(override)
        try:
            completions = _complete("/plugins update ")
            names = [c.text for c in completions]
            metadata = {c.text: c.display_meta_text for c in completions}

            assert "alpha" not in names
            assert "beta" in names
            assert "gamma" in names
            assert metadata["beta"] == "managed plugin"
            assert metadata["gamma"] == "managed plugin"
            assert "1" not in names
            assert "2" in names
            assert "3" in names
        finally:
            update_global_settings(old_settings)


def test_get_completions_for_plugins_remove_uses_selected_scope_and_local_indices(
    tmp_path: Path,
    monkeypatch,
) -> None:
    global_home = tmp_path / "global-home"
    project_home = tmp_path / "project-env"
    _write_plugin(project_home / "plugins", "project-a")
    _write_plugin(global_home / "plugins", "global-b")
    config_path = tmp_path / "fast-agent.yaml"
    config_path.write_text(
        f"default_model: passthrough\nhome: '{project_home.as_posix()}'\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("FAST_AGENT_HOME", global_home.as_posix())

    old_settings = get_settings()
    get_settings(config_path=str(config_path))
    try:
        completer = AgentCompleter(agents=["agent1"])

        default_names = _complete_names("/plugins remove ", completer)
        assert "global-b" in default_names
        assert "project-a" not in default_names
        assert "1" in default_names

        project_names = _complete_names("/plugins remove --project ", completer)
        assert "project-a" in project_names
        assert "global-b" not in project_names
        assert "1" in project_names

        option_names = _complete_names("/plugins remove --", completer)
        assert {"--global", "--project"} <= set(option_names)
    finally:
        update_global_settings(old_settings)


def test_get_completions_for_plugins_update_includes_global_and_disambiguates_names(
    tmp_path: Path,
    monkeypatch,
) -> None:
    global_home = tmp_path / "global-home"
    project_home = tmp_path / "project-env"
    project_plugins = project_home / "plugins"
    global_plugins = global_home / "plugins"
    _write_plugin(project_plugins, "shared")
    _mark_plugin_managed(project_plugins, "shared")
    _write_plugin(global_plugins, "global-only")
    _mark_plugin_managed(global_plugins, "global-only")
    _write_plugin(global_plugins, "shared")
    _mark_plugin_managed(global_plugins, "shared")
    config_path = tmp_path / "fast-agent.yaml"
    config_path.write_text(
        f"default_model: passthrough\nhome: '{project_home.as_posix()}'\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("FAST_AGENT_HOME", global_home.as_posix())

    old_settings = get_settings()
    get_settings(config_path=str(config_path))
    try:
        completer = AgentCompleter(agents=["agent1"])
        completions = _complete("/plugins update ", completer)
        names = [completion.text for completion in completions]

        assert "global-only" in names
        assert "shared" not in names
        assert {"1", "2", "3"} <= set(names)

        global_doc = Document(
            "/plugins update --global ",
            cursor_position=len("/plugins update --global "),
        )
        global_names = [
            completion.text for completion in completer.get_completions(global_doc, None)
        ]

        assert "global-only" in global_names
        assert "shared" in global_names
        assert "1" not in global_names
        assert {"2", "3"} <= set(global_names)
    finally:
        update_global_settings(old_settings)


def test_get_completions_for_plugins_update_omits_directory_alias_collisions(
    tmp_path: Path,
) -> None:
    home_root = tmp_path / ".fast-agent"
    plugin_root = home_root / "plugins"
    _write_plugin(plugin_root, "canonical")
    _mark_plugin_managed(plugin_root, "canonical")
    canonical_manifest = plugin_root / "canonical" / "plugin.yaml"
    canonical_manifest.write_text(
        canonical_manifest.read_text(encoding="utf-8").replace(
            "name: canonical",
            "name: search",
        ),
        encoding="utf-8",
    )
    _write_plugin(plugin_root, "search")
    _mark_plugin_managed(plugin_root, "search")
    search_manifest = plugin_root / "search" / "plugin.yaml"
    search_manifest.write_text(
        search_manifest.read_text(encoding="utf-8").replace(
            "name: search",
            "name: other",
        ),
        encoding="utf-8",
    )

    old_settings = get_settings()
    override = old_settings.model_copy(
        update={
            "home": str(home_root),
            "plugins": PluginsSettings(),
        }
    )
    update_global_settings(override)
    try:
        completions = _complete("/plugins update ")
        names = [completion.text for completion in completions]

        assert "search" not in names
        assert "other" in names
        assert {"1", "2"} <= set(names)
    finally:
        update_global_settings(old_settings)


def test_get_completions_for_plugins_registry() -> None:
    old_settings = get_settings()
    override = old_settings.model_copy(
        update={
            "plugins": PluginsSettings(
                marketplace_urls=[
                    "https://example.com/plugins-one.json",
                    "https://example.com/plugins-two.json",
                ]
            )
        }
    )
    update_global_settings(override)
    try:
        completions = _complete("/plugins registry ")
        names = [c.text for c in completions]

        assert "1" in names
        assert "2" in names
    finally:
        update_global_settings(old_settings)


def test_plugins_marketplace_alias_does_not_offer_registry_choices() -> None:
    old_settings = get_settings()
    override = old_settings.model_copy(
        update={
            "plugins": PluginsSettings(
                marketplace_urls=[
                    "https://example.com/plugins-one.json",
                    "https://example.com/plugins-two.json",
                ]
            )
        }
    )
    update_global_settings(override)
    try:
        names = _complete_names("/plugins marketplace ")

        assert "1" not in names
        assert "2" not in names
    finally:
        update_global_settings(old_settings)


def test_get_completions_for_cards_publish_flags() -> None:
    completions = _complete("/packs publish --")
    names = [c.text for c in completions]

    assert "--no-push" in names
    assert "--message" in names
    assert "--temp-dir" in names
    assert "--keep-temp" in names


def test_complete_agent_card_files_finds_md_and_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Test that _complete_agent_card_files finds AgentCard files."""
    (tmp_path / "agent.md").touch()
    (tmp_path / "agent_upper.MARKDOWN").touch()
    (tmp_path / "agent.yaml").touch()
    (tmp_path / "agent_upper.YAML").touch()
    (tmp_path / "agent.yml").touch()
    (tmp_path / "agent.txt").touch()

    completer = AgentCompleter(agents=["agent1"])

    monkeypatch.chdir(tmp_path)

    completions = list(completer._complete_agent_card_files(""))
    names = [c.text for c in completions]

    assert "agent.md" in names
    assert "agent_upper.MARKDOWN" in names
    assert "agent.yaml" in names
    assert "agent_upper.YAML" in names
    assert "agent.yml" in names
    assert "agent.txt" not in names


def test_get_completions_for_card_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Test get_completions provides file completions after /card."""
    (tmp_path / "agent.md").touch()

    monkeypatch.chdir(tmp_path)

    completions = _complete("/card load ")
    names = [c.text for c in completions]

    assert "agent.md" in names


def test_get_completions_for_card_command_flags() -> None:
    completer = AgentCompleter(agents=["agent1"])

    doc = Document(
        "/card load agent.md --",
        cursor_position=len("/card load agent.md --"),
    )
    completions = list(completer.get_completions(doc, None))
    names = [completion.text for completion in completions]

    assert names == ["--as-tool"]
    assert "--dump" not in names


def test_get_completions_skips_hidden_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Test that hidden files are not included in completions."""
    (tmp_path / ".hidden.json").touch()
    (tmp_path / "visible.json").touch()

    completer = AgentCompleter(agents=["agent1"])

    monkeypatch.chdir(tmp_path)

    completions = list(completer._complete_history_files(""))
    names = [c.text for c in completions]

    assert "visible.json" in names
    assert ".hidden.json" not in names


def test_completion_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Test that completions have correct metadata."""
    (tmp_path / "test.json").touch()
    (tmp_path / "test.md").touch()
    subdir = tmp_path / "subdir"
    subdir.mkdir()

    completer = AgentCompleter(agents=["agent1"])

    monkeypatch.chdir(tmp_path)

    completions = list(completer._complete_history_files(""))

    # Check metadata for each completion type
    for c in completions:
        # display_meta can be string or FormattedText, convert to string
        meta = str(c.display_meta) if c.display_meta else ""
        if c.text == "test.json":
            assert "JSON history" in meta
        elif c.text == "test.md":
            assert "Markdown" in meta
        elif c.text == "subdir/":
            assert "directory" in meta


def test_command_completions_still_work():
    """Test that regular command completions still work."""

    # Simulate typing "/hist"
    completions = _complete("/hist")
    names = [c.text for c in completions]

    # Should complete to history command
    assert "history" in names


def test_command_completions_normalize_case_without_stripping_buffer() -> None:

    completions = _complete("/HIST")
    names = [c.text for c in completions]

    assert "history" in names


def test_agent_completions_still_work():
    """Test that agent completions still work."""
    completer = AgentCompleter(agents=["test_agent", "other_agent"])

    # Simulate typing "@test"
    completions = _complete("@TEST", completer)
    names = [c.text for c in completions]

    assert "test_agent" in names
    assert "other_agent" not in names


def test_resource_mention_server_completion() -> None:
    completer = AgentCompleter(
        agents=["agent1"],
        current_agent="agent1",
        agent_provider=cast("AgentApp", _ProviderStub(_MentionAgentStub())),
    )

    names = _complete_names("^DE", completer)

    assert "demo:" in names


def test_resource_mention_server_completion_filters_connected_resource_servers() -> None:
    completer = AgentCompleter(
        agents=["agent1"],
        current_agent="agent1",
        agent_provider=cast("AgentApp", _ProviderStub(_MentionFilteredAgentStub())),
    )

    names = _complete_names("^", completer)

    assert "demo:" in names
    assert "file:" in names
    assert "url:" in names
    assert "offline:" not in names
    assert "nores:" not in names


def test_resource_mention_builtin_attachment_server_completion_meta() -> None:
    completer = AgentCompleter(
        agents=["agent1"],
        current_agent="agent1",
        agent_provider=cast("AgentApp", _ProviderStub(_MentionFilteredAgentStub())),
    )

    completions = _complete("^", completer)
    meta_by_text = {completion.text: completion.display_meta_text for completion in completions}

    assert meta_by_text["file:"] == "local file attachment"
    assert meta_by_text["url:"] == "remote URL attachment"
    assert meta_by_text["demo:"] == "connected mcp server (resources)"


def test_resource_mention_resource_and_template_completion() -> None:
    completer = AgentCompleter(
        agents=["agent1"],
        current_agent="agent1",
        agent_provider=cast("AgentApp", _ProviderStub(_MentionAgentStub())),
    )

    names = _complete_names("^demo:REPO://ITEMS/", completer)

    assert "repo://items/123" in names
    assert "repo://items/{id}{" in names


def test_resource_mention_local_file_completion_encodes_spaces() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        (base / "two words.txt").write_text("hi", encoding="utf-8")

        original_cwd = os.getcwd()
        try:
            os.chdir(tmpdir)
            completions = _complete("^file:./TWO")
        finally:
            os.chdir(original_cwd)

    assert any(completion.text == "./two%20words.txt" for completion in completions)


def test_resource_mention_local_file_completion_uses_completer_cwd() -> None:
    with tempfile.TemporaryDirectory() as shell_dir, tempfile.TemporaryDirectory() as process_dir:
        shell_base = Path(shell_dir)
        process_base = Path(process_dir)
        (shell_base / "shell note.txt").write_text("shell", encoding="utf-8")
        (process_base / "process note.txt").write_text("process", encoding="utf-8")

        completer = AgentCompleter(agents=["agent1"], cwd=shell_base)
        original_cwd = os.getcwd()
        try:
            os.chdir(process_base)
            completions = _complete("^file:./shell", completer)
        finally:
            os.chdir(original_cwd)

    names = [completion.text for completion in completions]
    assert "./shell%20note.txt" in names
    assert "./process%20note.txt" not in names


def test_resource_mention_url_completion_offers_http_schemes() -> None:

    completions = _complete("^url:H")

    names = [completion.text for completion in completions]
    assert "https://" in names
    assert "http://" in names


def test_server_result_list_validates_result_shape() -> None:
    assert AgentCompleter._server_result_list(object(), "demo") == []
    assert AgentCompleter._server_result_list({"demo": "not-list"}, "demo") == []
    assert AgentCompleter._server_result_list({"demo": ["one", 2]}, "demo") == ["one", 2]


def test_attach_command_completion_offers_clear_and_paths() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        (base / "report.pdf").write_bytes(b"%PDF-1.4")
        (base / "two words.pdf").write_bytes(b"%PDF-1.4")

        original_cwd = os.getcwd()
        try:
            os.chdir(tmpdir)
            completions = _complete("/attach t")
        finally:
            os.chdir(original_cwd)

    names = [completion.text for completion in completions]
    assert "'two words.pdf'" in names


def test_attach_command_completion_uses_completer_cwd() -> None:
    with tempfile.TemporaryDirectory() as shell_dir, tempfile.TemporaryDirectory() as process_dir:
        shell_base = Path(shell_dir)
        process_base = Path(process_dir)
        (shell_base / "two words.pdf").write_bytes(b"%PDF-1.4")
        (process_base / "temp.pdf").write_bytes(b"%PDF-1.4")

        completer = AgentCompleter(agents=["agent1"], cwd=shell_base)
        original_cwd = os.getcwd()
        try:
            os.chdir(process_base)
            completions = _complete("/attach t", completer)
        finally:
            os.chdir(original_cwd)

    names = [completion.text for completion in completions]
    assert "'two words.pdf'" in names
    assert "temp.pdf" not in names


def test_attach_command_completion_offers_https_hint() -> None:

    completions = _complete("/attach h")

    names = [completion.text for completion in completions]
    assert "https://" in names


def test_attach_command_completion_offers_clear_hint() -> None:

    completions = _complete("/attach C")

    names = [completion.text for completion in completions]
    assert "clear" in names


def test_attach_command_completion_quotes_windows_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("fast_agent.utils.commandline.os.name", "nt")

    completer = AgentCompleter(agents=["agent1"])
    completion = Completion(
        r"C:\Program Files\Tool\tool.exe",
        start_position=0,
        display=r"C:\Program Files\Tool\tool.exe",
        display_meta="path",
    )

    def _complete_shell_paths(
        partial: str, delete_len: int, max_results: int = 100
    ) -> list[Completion]:
        del partial, delete_len, max_results
        return [completion]

    monkeypatch.setattr(completer, "_complete_shell_paths", _complete_shell_paths)

    completions = _complete("/attach C:\\Pro", completer)

    names = [item.text for item in completions]
    assert '"C:\\Program Files\\Tool\\tool.exe"' in names


def test_resource_mention_argument_value_completion() -> None:
    completer = AgentCompleter(
        agents=["agent1"],
        current_agent="agent1",
        agent_provider=cast("AgentApp", _ProviderStub(_MentionAgentStub())),
    )

    doc = Document(
        "^demo:repo://items/{id}{id=7", cursor_position=len("^demo:repo://items/{id}{id=7")
    )
    completions = list(completer.get_completions(doc, None))
    names = [c.text for c in completions]

    assert "789" in names


def test_resource_mention_template_uri_with_balanced_placeholders_still_completes() -> None:
    completer = AgentCompleter(
        agents=["agent1"],
        current_agent="agent1",
        agent_provider=cast("AgentApp", _ProviderStub(_MentionAgentStub())),
    )

    text = "^demo:repo://items/{resourceId}"
    names = _complete_names(text, completer)

    assert "repo://items/{resourceId}{" in names


def test_resource_mention_argument_name_completion_supports_camel_case_placeholders() -> None:
    completer = AgentCompleter(
        agents=["agent1"],
        current_agent="agent1",
        agent_provider=cast("AgentApp", _ProviderStub(_MentionAgentStub())),
    )

    text = "^demo:repo://items/{resourceId}{R"
    names = _complete_names(text, completer)

    assert "resourceId=" in names


def test_resource_mention_argument_name_completion_supports_rfc6570_path_expressions() -> None:
    completer = AgentCompleter(
        agents=["agent1"],
        current_agent="agent1",
        agent_provider=cast("AgentApp", _ProviderStub(_MentionAgentStub())),
    )

    text = "^demo:repo://{owner}/{repo}/contents{/path*}{p"
    names = _complete_names(text, completer)

    assert "path=" in names


def test_resource_mention_argument_name_completion_for_later_segments() -> None:
    completer = AgentCompleter(
        agents=["agent1"],
        current_agent="agent1",
        agent_provider=cast("AgentApp", _ProviderStub(_MentionAgentStub())),
    )

    text = "^demo:repo://items/{owner}/{repo}{owner=octo,r"
    names = _complete_names(text, completer)

    assert "repo=" in names
    assert "123" not in names


def test_resource_mention_argument_value_completion_receives_context_args() -> None:
    mention_agent = _MentionAgentStub()
    completer = AgentCompleter(
        agents=["agent1"],
        current_agent="agent1",
        agent_provider=cast("AgentApp", _ProviderStub(mention_agent)),
    )

    text = "^demo:repo://items/{owner}/{repo}{owner=octo,repo=7"
    names = _complete_names(text, completer)

    assert "789" in names
    assert mention_agent.aggregator.last_completion_request is not None
    assert mention_agent.aggregator.last_completion_request["argument_name"] == "repo"
    assert mention_agent.aggregator.last_completion_request["context_args"] == {"owner": "octo"}


def test_resource_mention_malformed_context_falls_back() -> None:

    completions = _complete("^:broken")

    assert completions == []


async def _async_identity(value):
    await asyncio.sleep(0)
    return value


@pytest.mark.asyncio
async def test_run_async_completion_uses_owner_loop_from_worker_thread() -> None:
    completer = AgentCompleter(agents=["agent1"])

    result = await run_in_thread(
        lambda: completer._run_async_completion(lambda: _async_identity("ok"))
    )

    assert result == "ok"


@pytest.mark.asyncio
async def test_run_async_completion_on_owner_loop_does_not_create_coroutine() -> None:
    completer = AgentCompleter(agents=["agent1"])
    calls = 0

    def create_awaitable():
        nonlocal calls
        calls += 1
        return _async_identity("unreachable")

    result = completer._run_async_completion(create_awaitable)

    assert result is None
    assert calls == 0


@pytest.mark.asyncio
async def test_lazy_agent_completer_preserves_owner_loop_across_worker_thread() -> None:
    from fast_agent.commands.context import StaticAgentProvider
    from fast_agent.tools.tool_surface import ToolSurface
    from fast_agent.ui.prompt.input import build_lazy_agent_completer
    from tests.unit.fast_agent.ui.test_tool_mentions import _ToolAgent

    owner_loop = asyncio.get_running_loop()
    observed_loops: list[asyncio.AbstractEventLoop] = []

    class _LoopBoundAgent(_ToolAgent):
        async def tool_surface(self) -> ToolSurface:
            observed_loops.append(asyncio.get_running_loop())
            assert asyncio.get_running_loop() is owner_loop
            return await super().tool_surface()

    provider = StaticAgentProvider({"agent1": _LoopBoundAgent()})
    lazy_completer = build_lazy_agent_completer(
        agents=["agent1"],
        current_agent="agent1",
        agent_provider=provider,
    )

    completions = await run_in_thread(
        lambda: list(lazy_completer.get_completions(Document("/tools "), CompleteEvent()))
    )

    assert observed_loops == [owner_loop]
    assert "select" in {completion.text for completion in completions}


@pytest.mark.asyncio
async def test_run_async_completion_without_owner_loop_times_out() -> None:
    completer = AgentCompleter(agents=["agent1"])
    completer._owner_loop = None
    completer._completion_wait_timeout_seconds = 0.05

    result = await run_in_thread(lambda: completer._run_async_completion(lambda: asyncio.sleep(5)))

    assert result is None


@pytest.mark.asyncio
async def test_run_async_completion_does_not_migrate_when_owner_loop_stopped() -> None:
    stopped_loop = asyncio.new_event_loop()
    stopped_loop.close()
    completer = AgentCompleter(agents=["agent1"], owner_loop=stopped_loop)
    calls = 0

    def create_awaitable():
        nonlocal calls
        calls += 1
        return _async_identity("unreachable")

    result = await run_in_thread(lambda: completer._run_async_completion(create_awaitable))

    assert result is None
    assert calls == 0


@pytest.mark.asyncio
async def test_plugin_completion_uses_owner_loop_from_worker_thread() -> None:
    owner_loop = asyncio.get_running_loop()
    observed_loops: list[asyncio.AbstractEventLoop] = []
    completer = AgentCompleter(agents=["agent1"])

    from fast_agent.command_actions.models import PluginCommandCompletion

    async def _plugin_hook() -> list[PluginCommandCompletion | str]:
        observed_loops.append(asyncio.get_running_loop())
        assert asyncio.get_running_loop() is owner_loop
        return ["alpha"]

    result = await run_in_thread(lambda: completer._run_plugin_command_completion(_plugin_hook))

    assert result == ["alpha"]
    assert observed_loops == [owner_loop]


@pytest.mark.asyncio
async def test_tools_completion_uses_cached_surface_without_network_or_status_calls() -> None:
    from mcp_types import Tool

    from fast_agent.agents.agent_types import AgentConfig
    from fast_agent.agents.mcp_agent import McpAgent
    from fast_agent.commands.context import StaticAgentProvider
    from fast_agent.mcp.definition_tags import ServerToolCacheState
    from fast_agent.mcp.mcp_aggregator import NamespacedTool
    from fast_agent.ui.prompt.input import build_lazy_agent_completer

    agent = McpAgent(config=AgentConfig(name="agent1", servers=["huggingface_co"]))
    forbidden_calls: list[str] = []

    async def fail_load(*, force_connect: bool = False) -> None:
        forbidden_calls.append("load_servers")
        raise AssertionError("load_servers must not be called during /tools completion")

    async def fail_refresh(*args, **kwargs):
        forbidden_calls.append("_refresh_server_tools")
        raise AssertionError("_refresh_server_tools must not be called during /tools completion")

    from fast_agent.mcp.mcp_aggregator import ServerStatus

    async def fail_status(*, initialize: bool = True) -> dict[str, ServerStatus]:
        forbidden_calls.append("collect_server_status")
        raise AssertionError("collect_server_status must not be called during /tools completion")

    agent._aggregator.load_servers = fail_load  # type: ignore[method-assign]
    agent._aggregator._refresh_server_tools = fail_refresh  # type: ignore[method-assign]
    agent._aggregator.collect_server_status = fail_status  # type: ignore[method-assign]

    provider = StaticAgentProvider({"agent1": agent})
    lazy_completer = build_lazy_agent_completer(
        agents=["agent1"],
        current_agent="agent1",
        agent_provider=provider,
    )

    # Cold agent: zero load/refresh/status calls.
    cold = await run_in_thread(
        lambda: list(lazy_completer.get_completions(Document("/tools view "), CompleteEvent()))
    )
    assert cold == []
    assert forbidden_calls == []

    # Warmed bypass/partial server: returns cached tool name with zero refresh/status calls.
    tool = Tool(name="hf_jobs", description="Run HF jobs", input_schema={"type": "object"})
    agent._aggregator._attached_server_names.append("huggingface_co")
    agent._aggregator._server_cache_states["huggingface_co"] = ServerToolCacheState(
        server_name="huggingface_co",
        mode="bypass",
        is_partial=True,
    )
    agent._aggregator._namespaced_tool_map["huggingface_co__hf_jobs"] = NamespacedTool(
        tool=tool,
        server_name="huggingface_co",
        namespaced_tool_name="huggingface_co__hf_jobs",
    )

    warmed = await run_in_thread(
        lambda: list(lazy_completer.get_completions(Document("/tools view hf"), CompleteEvent()))
    )
    assert "huggingface_co__hf_jobs" in {completion.text for completion in warmed}
    assert forbidden_calls == []


@pytest.mark.asyncio
async def test_events_command_completions_subcommands_servers_events_args_and_ids() -> None:
    from types import SimpleNamespace
    from typing import cast

    from fast_agent.commands.context import StaticAgentProvider
    from fast_agent.mcp.events_extension import (
        EventDescriptor,
        ListEventsResult,
        PollEventsResult,
    )
    from fast_agent.mcp.events_subscriptions import EventSubscriptionManager, OpenEventStream

    class _EventAggregator:
        def __init__(self) -> None:
            self.server_names = ["jobs", "my jobs", "plain"]
            self.list_calls = 0
            self.events = EventSubscriptionManager(self)

        def can_hold_event_stream(self, server_name: str) -> bool:
            return True

        async def open_event_stream(
            self,
            server_name: str,
            name: str,
            arguments: dict[str, Any] | None = None,
            *,
            cursor: str | None = None,
            max_age_ms: int | None = None,
        ) -> OpenEventStream:
            del server_name, name, arguments, cursor, max_age_ms
            raise NotImplementedError

        def events_capable_servers(self) -> frozenset[str]:
            return frozenset({"jobs", "my jobs"})

        async def list_events(
            self, server_name: str, cursor: str | None = None
        ) -> ListEventsResult:
            del server_name, cursor
            self.list_calls += 1
            return ListEventsResult(
                events=[
                    EventDescriptor(
                        name="job.status_changed",
                        description="Job stage changed",
                        delivery=["poll"],
                        input_schema={
                            "type": "object",
                            "properties": {
                                "verbose": {"type": "boolean"},
                                "job_id": {"type": "string", "description": "Job ID"},
                            },
                            "required": ["job_id"],
                        },
                    ),
                    EventDescriptor(name="job.log_line", delivery=["push"]),
                    EventDescriptor(name="job.webhook_alert", delivery=["webhook"]),
                ]
            )

        async def poll_events(
            self,
            server_name: str,
            name: str,
            arguments: dict[str, object] | None = None,
            *,
            cursor: str | None = None,
            max_age_ms: int | None = None,
            max_events: int | None = None,
        ) -> PollEventsResult:
            del server_name, name, arguments, cursor, max_age_ms, max_events
            return PollEventsResult(events=[], cursor="c1")

    aggregator = _EventAggregator()
    agent = SimpleNamespace(aggregator=aggregator)
    provider = StaticAgentProvider({"main": agent})
    completer = AgentCompleter(
        agents=["main"],
        agent_provider=cast("AgentApp", provider),
        current_agent="main",
    )

    def _complete(text: str) -> list[str]:
        return [
            completion.text
            for completion in completer.get_completions(Document(text), CompleteEvent())
        ]

    # 1. Subcommands
    assert set(_complete("/events ")) == {"list", "subscribe", "poll", "unsubscribe", "select"}

    # 2. Events-capable servers for list and subscribe (spaces quoted via shlex.quote)
    assert _complete("/events list ") == ["jobs", "'my jobs'"]
    assert _complete("/events subscribe ") == ["jobs", "'my jobs'"]
    quoted_completions = list(
        completer.get_completions(Document("/events subscribe 'my"), CompleteEvent())
    )
    assert [(c.text, c.start_position) for c in quoted_completions] == [("'my jobs'", -3)]

    # 3. Uncached descriptors: never blocks, schedules background fetch
    assert _complete("/events subscribe jobs ") == []
    await asyncio.sleep(0)
    assert aggregator.list_calls == 1

    # 4. Cached descriptors: poll and usable push (webhook-only hidden)
    assert _complete("/events subscribe jobs ") == ["job.status_changed", "job.log_line"]
    await aggregator.events.list_descriptors("my jobs")
    assert _complete("/events subscribe 'my jobs' ") == ["job.status_changed", "job.log_line"]
    assert _complete("/events subscribe 'my jobs' job.status_changed ") == [
        "job_id=",
        "verbose=",
        "--no-wake",
        "--once",
        "--every",
        "--poll",
        "--push",
    ]

    # Live hides exact matches, so show how to reach the next completion menu.
    from fast_agent.ui.prompt.completion_adapter import CompletionAdapter, CompletionQuery

    live = CompletionAdapter(agents=["main"], current_agent="main", agent_provider=provider)
    server = "/events subscribe 'my jobs'"
    _, hint = live.query(CompletionQuery(server))
    assert hint == "space for events"
    _, hint = live.query(CompletionQuery(f"{server} job.stat"))
    assert hint is None
    event = f"{server} job.status_changed"
    edits, hint = live.query(CompletionQuery(event))
    assert hint == "space for arguments"
    assert [edit.text for edit in edits] == ["job.status_changed "]
    args, hint = live.query(CompletionQuery(event + " "))
    assert hint != "space for arguments"
    assert args[0].text == "job_id="

    # 5. Arguments (required first) + flags, skipping present keys/flags (and --poll/--push mutually exclusive)
    args_and_flags = _complete("/events subscribe jobs job.status_changed ")
    assert args_and_flags == [
        "job_id=",
        "verbose=",
        "--no-wake",
        "--once",
        "--every",
        "--poll",
        "--push",
    ]
    assert _complete("/events subscribe jobs job.status_changed job_id=abc --wake --push ") == [
        "verbose=",
        "--once",
        "--every",
    ]
    assert _complete("/events subscribe jobs job.status_changed --every ") == []

    # 6. Poll and unsubscribe IDs
    sub = await aggregator.events.subscribe("jobs", "job.status_changed", {"job_id": "abc"})
    assert _complete("/events poll ") == [sub.key]
    assert _complete("/events unsubscribe ") == [sub.key, "all"]
    await aggregator.events.aclose()


def test_prompt_command_completes_mcp_prompts_alongside_subcommands() -> None:
    from mcp_types import Prompt

    class _PromptAgent:
        async def list_prompts(self, namespace: str | None = None):
            del namespace
            return {
                "tasks": [
                    Prompt(name="tasks_test_plan", description="Walk through MCP Tasks"),
                    Prompt(name="list", description="Server prompt colliding with subcommand"),
                ],
                "other": [
                    Prompt(name="shared", description="From other"),
                ],
                "extra": [
                    Prompt(name="shared", description="From extra"),
                ],
            }

    completer = AgentCompleter(
        agents=["agent"],
        current_agent="agent",
        agent_provider=cast("Any", _ProviderStub(_PromptAgent())),
    )
    all_completions = list(completer.get_completions(Document("/prompt "), CompleteEvent()))
    assert [c.text for c in all_completions] == [
        "tasks_test_plan",
        "tasks-list",
        "other-shared",
        "extra-shared",
        "list",
        "load",
    ]
    assert "tasks · Walk through MCP Tasks" in str(all_completions[0].display_meta_text)

    filtered = list(completer.get_completions(Document("/prompt tas"), CompleteEvent()))
    assert [c.text for c in filtered] == ["tasks_test_plan", "tasks-list"]
