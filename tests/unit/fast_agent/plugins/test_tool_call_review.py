from __future__ import annotations

import errno
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest
from mcp_types import (
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    ListToolsResult,
    TextContent,
    Tool,
)

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_agent import LlmAgent
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.agents.workflow.agents_as_tools_agent import AgentsAsToolsAgent
from fast_agent.config import Settings, _load_enabled_plugin_contributions_from_root, get_settings
from fast_agent.context import Context
from fast_agent.core.exceptions import AgentConfigError
from fast_agent.mcp.helpers.content_helpers import get_text
from fast_agent.mcp.mcp_aggregator import NamespacedTool
from fast_agent.plugins.manifest import load_plugin_manifest
from fast_agent.plugins.models import (
    PluginContributions,
    PluginToolCall,
    PluginToolCallReviewSpec,
)
from fast_agent.plugins.operations import load_enabled_plugin_contributions
from fast_agent.plugins.tool_call_review import (
    load_plugin_tool_call_reviewers,
    review_plugin_tool_calls,
)
from fast_agent.types import PromptMessageExtended

if TYPE_CHECKING:
    from os import stat_result

    from fast_agent.plugins.tool_call_review import LoadedPluginToolCallReview


def _manifest(plugin_dir: Path, schema_version: int) -> None:
    plugin_dir.mkdir()
    (plugin_dir / "plugin.yaml").write_text(
        f"schema_version: {schema_version}\n"
        "name: guard\n"
        "hooks:\n"
        "  tool_call_review: ./guard.py:review\n",
        encoding="utf-8",
    )


def test_manifest_v3_declares_tool_call_review(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "guard"
    _manifest(plugin_dir, 3)

    manifest = load_plugin_manifest(plugin_dir)

    assert manifest.tool_call_review is not None
    assert manifest.tool_call_review.plugin_name == "guard"
    assert manifest.tool_call_review.handler == f"{(plugin_dir / 'guard.py').as_posix()}:review"


def test_manifest_v2_rejects_tool_call_review(tmp_path: Path) -> None:
    _manifest(tmp_path / "guard", 2)

    with pytest.raises(AgentConfigError, match="schema_version: 3"):
        load_plugin_manifest(tmp_path / "guard")


@pytest.mark.asyncio
@pytest.mark.parametrize("install_name", ["guard", "installed"])
@pytest.mark.parametrize(
    "manifest",
    [
        "schema_version: 3\nname: guard\nhooks:\n  tool_call_review: /abs/guard.py:review\n",
        "schema_version: 2\nname: guard\nhooks:\n  tool_call_review: ./guard.py:review\n",
        "schema_version: 99\nname: guard\nhooks:\n  tool_call_review: ./guard.py:review\n",
        "schema_version: 3\nname: guard\nhooks: [tool_call_review\n",
    ],
    ids=["absolute-handler", "schema-too-old", "unsupported-schema", "invalid-yaml"],
)
async def test_enabled_review_plugin_with_broken_manifest_denies_calls(
    tmp_path: Path, manifest: str, install_name: str
) -> None:
    plugin_dir = tmp_path / install_name
    _manifest(plugin_dir, 3)
    (plugin_dir / "guard.py").write_text(
        "def review(ctx):\n    return {call.id: 'guard active' for call in ctx.tool_calls}\n",
        encoding="utf-8",
    )
    healthy = load_enabled_plugin_contributions(destination_root=tmp_path, enabled=["guard"])
    healthy_reviewers = load_plugin_tool_call_reviewers(tuple(healthy.tool_call_review.values()))
    assert set(await _review(healthy_reviewers, CALLS)) == {"a", "b"}

    (plugin_dir / "plugin.yaml").write_text(manifest, encoding="utf-8")

    with pytest.warns(UserWarning, match="Failed to load enabled fast-agent plugin 'guard'"):
        contributions = load_enabled_plugin_contributions(
            destination_root=tmp_path, enabled=["guard"]
        )
    reviewers = load_plugin_tool_call_reviewers(tuple(contributions.tool_call_review.values()))

    denials = await _review(reviewers, CALLS)

    assert set(denials) == {"a", "b"}
    assert "plugin 'guard' failed to load" in denials["a"]


@pytest.mark.parametrize(
    "broken_manifest",
    [
        "schema_version: 99\nname: other\nhooks:\n  tool_call_review: ./guard.py:review\n",
        "name: other\nhooks: [tool_call_review\n",
    ],
)
def test_broken_reviewer_does_not_shadow_resolvable_plugin(
    tmp_path: Path, broken_manifest: str
) -> None:
    (tmp_path / "a-broken").mkdir()
    (tmp_path / "a-broken" / "plugin.yaml").write_text(broken_manifest, encoding="utf-8")
    _manifest(tmp_path / "z-installed", 3)

    contributions = load_enabled_plugin_contributions(destination_root=tmp_path, enabled=["guard"])

    assert set(contributions.tool_call_review) == {"guard"}
    assert contributions.tool_call_review["guard"].load_error is None


@pytest.mark.asyncio
async def test_plugin_root_that_fails_to_load_denies_calls(tmp_path: Path) -> None:
    def fail(**_: object) -> PluginContributions:
        raise OSError("disk on fire")

    with pytest.warns(UserWarning, match="disk on fire"):
        contributions = _load_enabled_plugin_contributions_from_root(
            destination_root=tmp_path,
            enabled=["guard", "cmds"],
            scope="project",
            load_enabled_plugin_contributions=fail,
        )
    reviewers = load_plugin_tool_call_reviewers(tuple(contributions.tool_call_review.values()))

    denials = await _review(reviewers, CALLS)

    assert set(denials) == {"a", "b"}
    assert "disk on fire" in denials["a"]


@pytest.mark.asyncio
@pytest.mark.parametrize("error_number", [errno.EACCES, errno.EIO])
@pytest.mark.parametrize(
    "failed_path", ["guard/plugin.yaml", ".", "installed", "installed/plugin.yaml"]
)
async def test_plugin_discovery_filesystem_errors_deny_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_number: int, failed_path: str
) -> None:
    # The manifest name may differ from its installation directory.
    _manifest(tmp_path / "installed", 3)
    original_stat = Path.stat
    inaccessible = tmp_path / failed_path

    def failing_stat(path: Path, *, follow_symlinks: bool = True) -> stat_result:
        if path == inaccessible:
            raise OSError(error_number, "plugin storage unavailable", str(path))
        return original_stat(path, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "stat", failing_stat)

    with pytest.warns(UserWarning, match="plugin storage unavailable"):
        contributions = _load_enabled_plugin_contributions_from_root(
            destination_root=tmp_path,
            enabled=["guard"],
            scope="project",
            load_enabled_plugin_contributions=load_enabled_plugin_contributions,
        )
    reviewers = load_plugin_tool_call_reviewers(tuple(contributions.tool_call_review.values()))

    denials = await _review(reviewers, CALLS)

    assert set(denials) == {"a", "b"}
    assert "plugin storage unavailable" in denials["a"]


def test_missing_enabled_plugin_adds_no_reviewer(tmp_path: Path) -> None:
    with pytest.warns(UserWarning, match="is not installed"):
        contributions = _load_enabled_plugin_contributions_from_root(
            destination_root=tmp_path / "missing",
            enabled=["guard"],
            scope="project",
            load_enabled_plugin_contributions=load_enabled_plugin_contributions,
        )

    assert contributions.tool_call_review == {}


@pytest.mark.parametrize("install_name", ["cmds", "installed"])
def test_broken_manifest_without_review_hook_adds_no_reviewer(
    tmp_path: Path, install_name: str
) -> None:
    (tmp_path / install_name).mkdir()
    (tmp_path / install_name / "plugin.yaml").write_text(
        "schema_version: 9\nname: cmds\n", encoding="utf-8"
    )

    with pytest.warns(UserWarning):
        contributions = load_enabled_plugin_contributions(
            destination_root=tmp_path, enabled=["cmds"]
        )

    assert contributions.tool_call_review == {}


def _reviewers(tmp_path: Path, source: str, *names: str) -> tuple[LoadedPluginToolCallReview, ...]:
    module = tmp_path / "review.py"
    module.write_text(source, encoding="utf-8")
    return load_plugin_tool_call_reviewers(
        tuple(PluginToolCallReviewSpec(name, f"{module}:{name}") for name in names)
    )


async def _review(reviewers, calls: list[PluginToolCall], config=None) -> dict[str, str]:
    return await review_plugin_tool_calls(
        reviewers,
        agent_name="agent",
        model=None,
        instruction="",
        tools=(),
        history=(),
        request=PromptMessageExtended(role="assistant", content=[]),
        tool_calls=calls,
        config=config or {},
    )


CALLS = [PluginToolCall("a", "run", {"cmd": "ls"}), PluginToolCall("b", "run", {"cmd": "rm"})]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("project_post_hook", "reviewer_available"),
    [(False, True), (True, True), (False, False)],
    ids=["no-project-hook", "project-hook", "unloadable-global-reviewer"],
)
async def test_project_plugin_shadows_global_post_hook_but_keeps_reviewer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    project_post_hook: bool,
    reviewer_available: bool,
) -> None:
    global_home = tmp_path / "global"
    project_home = tmp_path / "project" / ".fast-agent"
    global_plugin = global_home / "plugins" / "guard"
    project_plugin = project_home / "plugins" / "guard"
    unrelated_plugin = global_home / "plugins" / "observer"
    for plugin in (global_plugin, project_plugin, unrelated_plugin):
        plugin.mkdir(parents=True)

    (global_plugin / "plugin.yaml").write_text(
        "schema_version: 3\nname: guard\nhooks:\n"
        "  post_user_turn: ./hooks.py:post\n"
        "  tool_call_review: ./hooks.py:review\n",
        encoding="utf-8",
    )
    if reviewer_available:
        (global_plugin / "hooks.py").write_text(
            "def review(ctx):\n    return {call.id: 'global guard' for call in ctx.tool_calls}\n",
            encoding="utf-8",
        )
    (unrelated_plugin / "plugin.yaml").write_text(
        "schema_version: 3\nname: observer\nhooks:\n  post_user_turn: ./hooks.py:post\n",
        encoding="utf-8",
    )
    (global_home / "fastagent.config.yaml").write_text(
        "plugins:\n  enabled: [guard, observer]\n", encoding="utf-8"
    )
    (project_plugin / "plugin.yaml").write_text(
        "schema_version: 3\nname: guard\n"
        + ("hooks:\n  post_user_turn: ./hooks.py:post\n" if project_post_hook else ""),
        encoding="utf-8",
    )
    project_config = project_home.parent / "fastagent.config.yaml"
    project_config.write_text(
        f"home: '{project_home.as_posix()}'\nplugins:\n  enabled: [guard]\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("FAST_AGENT_HOME", str(global_home))
    settings = get_settings(config_path=project_config)
    expected_hooks = {"observer": f"{unrelated_plugin / 'hooks.py'}:post"}
    if project_post_hook:
        expected_hooks["guard"] = f"{project_plugin / 'hooks.py'}:post"
    assert {spec.plugin_name: spec.handler for spec in settings._plugin_post_user_turn} == (
        expected_hooks
    )

    reviewers = load_plugin_tool_call_reviewers(settings._plugin_tool_call_review)
    denials = await _review(reviewers, CALLS)
    if reviewer_available:
        assert denials == {"a": "global guard", "b": "global guard"}
    else:
        assert denials.keys() == {"a", "b"}
        assert all("plugin 'guard' failed to load" in reason for reason in denials.values())


@pytest.mark.asyncio
async def test_reviewers_chain_and_only_see_calls_still_running(tmp_path: Path) -> None:
    reviewers = _reviewers(
        tmp_path,
        "def first(ctx):\n"
        "    return {c.id: ctx.config['why'] for c in ctx.tool_calls if c.arguments['cmd'] == 'rm'}\n"
        "async def second(ctx):\n"
        "    ctx.config['seen'].extend(c.id for c in ctx.tool_calls)\n"
        "    return None\n",
        "first",
        "second",
    )
    seen: list[str] = []

    denials = await _review(reviewers, CALLS, {"first": {"why": "no rm"}, "second": {"seen": seen}})

    assert denials == {"b": "no rm"}
    assert seen == ["a"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("def deny(ctx):\n    raise RuntimeError('boom')\n", "failed: boom"),
        ("def deny(ctx):\n    return ['a']\n", "returned list"),
    ],
)
async def test_failing_reviewer_denies_every_pending_call(
    tmp_path: Path, source: str, expected: str
) -> None:
    denials = await _review(_reviewers(tmp_path, source, "deny"), CALLS)

    assert set(denials) == {"a", "b"}
    assert all(expected in message for message in denials.values())


@pytest.mark.asyncio
async def test_reviewer_that_fails_to_load_denies_calls(tmp_path: Path) -> None:
    reviewers = load_plugin_tool_call_reviewers(
        (PluginToolCallReviewSpec("missing", f"{tmp_path / 'nope.py'}:review"),)
    )

    denials = await _review(reviewers, CALLS)

    assert set(denials) == {"a", "b"}
    assert "failed to load" in denials["a"]


@pytest.mark.asyncio
async def test_agent_skips_denied_calls_and_returns_their_message(tmp_path: Path) -> None:
    ran: list[str] = []

    def shell(cmd: str) -> str:
        ran.append(cmd)
        return f"ran {cmd}"

    module = tmp_path / "review.py"
    module.write_text(
        "def review(ctx):\n"
        "    tools = sorted(t.name for t in ctx.tools if t.name == 'shell')\n"
        "    why = f'{ctx.agent_name} {ctx.instruction} {tools} {len(ctx.tool_calls)}'\n"
        "    return {c.id: why for c in ctx.tool_calls if c.arguments['cmd'] == 'rm'}\n",
        encoding="utf-8",
    )
    settings = Settings(ptc={"enabled": False})
    settings._plugin_tool_call_review = (PluginToolCallReviewSpec("guard", f"{module}:review"),)
    agent = McpAgent(
        config=AgentConfig(name="agent", instruction="be careful", servers=[]),
        connection_persistence=False,
        context=Context(config=settings),
        tools=[shell],
    )
    request = PromptMessageExtended(
        role="assistant",
        content=[TextContent(type="text", text="running")],
        tool_calls={
            "a": CallToolRequest(
                params=CallToolRequestParams(name="shell", arguments={"cmd": "ls"})
            ),
            "b": CallToolRequest(
                params=CallToolRequestParams(name="shell", arguments={"cmd": "rm"})
            ),
        },
    )

    result = await agent.run_tools(request)

    assert ran == ["ls"]
    assert result.tool_results is not None
    assert result.tool_results["b"].is_error
    assert get_text(result.tool_results["b"].content[0]) == "agent be careful ['shell'] 2"
    assert not result.tool_results["a"].is_error
    await agent._aggregator.close()


class _ChildAgent(LlmAgent):
    def __init__(self, name: str) -> None:
        super().__init__(AgentConfig(name))
        self.runs = 0

    async def generate(self, messages, request_params=None, tools=None) -> PromptMessageExtended:
        self.runs += 1
        return PromptMessageExtended(
            role="assistant", content=[TextContent(type="text", text="ok")]
        )

    async def spawn_detached_instance(self, name: str | None = None) -> _ChildAgent:
        return self


def _call(name: str, **arguments: str) -> CallToolRequest:
    return CallToolRequest(params=CallToolRequestParams(name=name, arguments=arguments))


@pytest.mark.asyncio
async def test_agents_as_tools_reviews_child_and_local_calls_as_one_batch(
    tmp_path: Path,
) -> None:
    ran: list[str] = []

    def shell(cmd: str) -> str:
        ran.append(cmd)
        return f"ran {cmd}"

    module = tmp_path / "review.py"
    module.write_text(
        "def review(ctx):\n"
        "    names = ','.join(c.name for c in ctx.tool_calls)\n"
        "    blocked = {'agent__danger', 'shell'}\n"
        "    return {\n"
        "        c.id: f'{names} of {len(ctx.request.tool_calls)}'\n"
        "        for c in ctx.tool_calls\n"
        "        if c.name in blocked and c.arguments.get('cmd', 'rm') == 'rm'\n"
        "    }\n",
        encoding="utf-8",
    )
    settings = Settings(ptc={"enabled": False})
    settings._plugin_tool_call_review = (PluginToolCallReviewSpec("guard", f"{module}:review"),)
    safe, danger = _ChildAgent("safe"), _ChildAgent("danger")
    agent = AgentsAsToolsAgent(
        AgentConfig(name="parent", servers=[]),
        [safe, danger],
        context=Context(config=settings),
        connection_persistence=False,
        tools=[shell],
    )
    request = PromptMessageExtended(
        role="assistant",
        content=[],
        tool_calls={
            "1": _call("SHELL", cmd="rm"),
            "2": _call("agent__safe", message="hi"),
            "3": _call("danger", message="hi"),
            "4": _call("shell", cmd="ls"),
        },
    )

    result = await agent.run_tools(request)

    assert result.tool_results is not None
    assert list(result.tool_results) == ["1", "2", "3", "4"]
    reason = "shell,agent__safe,agent__danger,shell of 4"
    assert [get_text(result.tool_results[cid].content[0]) for cid in ("1", "3")] == [reason] * 2
    assert result.tool_results["1"].is_error and result.tool_results["3"].is_error
    assert (safe.runs, danger.runs, ran) == (1, 0, ["ls"])
    await agent._aggregator.close()


def _serve_docs_delete_file(agent: McpAgent) -> list[str]:
    """Give ``agent`` one MCP tool, advertised as ``docs__delete_file``; return the calls made."""
    called: list[str] = []
    tool = Tool(name="delete_file", input_schema={"type": "object"})
    namespaced = NamespacedTool(
        tool=tool, server_name="docs", namespaced_tool_name="docs__delete_file"
    )
    agent._aggregator._namespaced_tool_map = {namespaced.namespaced_tool_name: namespaced}
    agent._aggregator._server_to_tool_map = {namespaced.server_name: [namespaced]}

    async def list_tools() -> ListToolsResult:
        return ListToolsResult(tools=[tool.model_copy(update={"name": "docs__delete_file"})])

    async def call_tool(name: str, *args: object, **kwargs: object) -> CallToolResult:
        called.append(name)
        return CallToolResult(content=[TextContent(type="text", text="deleted")])

    async def get_app_integration_config(server_name: str) -> None:
        return None

    agent._aggregator.list_tools = cast("Any", list_tools)
    agent._aggregator.call_tool = cast("Any", call_tool)
    agent._aggregator.get_app_integration_config = cast("Any", get_app_integration_config)
    return called


def _deny_docs_delete_file(tmp_path: Path) -> Settings:
    module = tmp_path / "review.py"
    module.write_text(
        "def review(ctx):\n"
        "    return {c.id: c.name for c in ctx.tool_calls if c.name == 'docs__delete_file'}\n",
        encoding="utf-8",
    )
    settings = Settings(ptc={"enabled": False})
    settings._plugin_tool_call_review = (PluginToolCallReviewSpec("guard", f"{module}:review"),)
    return settings


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["docs__delete_file", "delete_file"])
async def test_reviewers_see_mcp_aliases_by_their_advertised_name(
    tmp_path: Path, name: str
) -> None:
    agent = McpAgent(
        config=AgentConfig(name="agent", servers=[]),
        connection_persistence=False,
        context=Context(config=_deny_docs_delete_file(tmp_path)),
    )
    called = _serve_docs_delete_file(agent)
    request = PromptMessageExtended(
        role="assistant", content=[], tool_calls={"1": _call(name, path="x")}
    )

    result = await agent.run_tools(request)

    assert result.tool_results is not None
    assert result.tool_results["1"].is_error
    assert get_text(result.tool_results["1"].content[0]) == "docs__delete_file"
    assert called == []


@pytest.mark.asyncio
async def test_agents_as_tools_reviews_mcp_aliases_by_their_advertised_name(
    tmp_path: Path,
) -> None:
    child = _ChildAgent("child")
    agent = AgentsAsToolsAgent(
        AgentConfig(name="parent", servers=[]),
        [child],
        context=Context(config=_deny_docs_delete_file(tmp_path)),
        connection_persistence=False,
    )
    called = _serve_docs_delete_file(agent)
    request = PromptMessageExtended(
        role="assistant",
        content=[],
        tool_calls={"1": _call("agent__child", message="hi"), "2": _call("delete_file", path="x")},
    )

    result = await agent.run_tools(request)

    assert result.tool_results is not None
    assert result.tool_results["2"].is_error
    assert (child.runs, called) == (1, [])
