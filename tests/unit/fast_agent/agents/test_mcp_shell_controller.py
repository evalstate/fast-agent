"""Contract, runtime-annotation, and decoupling tests for McpShellController."""

import ast
import inspect
from pathlib import Path
from typing import Any, cast, get_type_hints
from unittest.mock import patch

import pytest

from fast_agent.agents import mcp_agent, mcp_shell_controller
from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.agents.mcp_shell_controller import (
    McpShellController,
    ShellEditToolFlags,
    ShellEditToolMode,
    WarningSurface,
)
from fast_agent.config import Settings, ShellSettings
from fast_agent.constants import DEFAULT_TERMINAL_OUTPUT_BYTE_LIMIT
from fast_agent.context import Context
from fast_agent.core.logging.logger import get_logger
from fast_agent.interfaces import FastAgentLLMProtocol
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.mcp.tool_execution_handler import ToolExecutionHandler
from fast_agent.tools.file_read_access import TOOL_FILE_READS, FileReadAccess
from fast_agent.types import RequestParams
from fast_agent.ui import console


class _StandaloneRuntimeHost:
    """Minimal RuntimeHost proving McpShellController operates without McpAgent."""

    @property
    def file_read_access(self) -> FileReadAccess:
        return TOOL_FILE_READS

    def tool_handler_for(
        self, request_params: RequestParams | None = None
    ) -> ToolExecutionHandler | None:
        del request_params
        return None


def test_mcp_agent_reexports_and_runtime_type_hints_resolve() -> None:
    assert mcp_agent.ShellEditToolMode is ShellEditToolMode
    assert mcp_agent.ShellEditToolFlags is ShellEditToolFlags

    assert "write_text_file" in get_type_hints(ShellEditToolFlags)
    assert get_type_hints(ShellEditToolFlags.from_mode)["return"] is ShellEditToolFlags
    assert "tool_profile" in get_type_hints(mcp_shell_controller._ShellRuntimeSettings)
    assert "host" in get_type_hints(McpShellController.__init__)

    for _, member in inspect.getmembers(McpShellController):
        if inspect.isfunction(member):
            get_type_hints(member)
        elif isinstance(member, property) and member.fget is not None:
            get_type_hints(member.fget)


def test_controller_has_no_mcp_agent_dependency_or_private_reach_ins() -> None:
    source = Path(mcp_shell_controller.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)

    imported_modules = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    }
    assert "fast_agent.agents.mcp_agent" not in imported_modules

    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert "McpAgent" not in names

    # Controller may only touch private attributes on `self`, never on another object.
    foreign_private_attrs = [
        f"{ast.unparse(node.value)}.{node.attr}"
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and node.attr.startswith("_")
        and not (node.attr.startswith("__") and node.attr.endswith("__"))
        and not (isinstance(node.value, ast.Name) and node.value.id == "self")
        and node.attr not in {"_fast_agent_no_home", "_fast_agent_home"}
    ]
    assert foreign_private_attrs == []


@pytest.mark.asyncio
async def test_controller_operates_standalone_and_owns_runtime_lifecycle(tmp_path: Path) -> None:
    warnings_recorded: list[tuple[str, WarningSurface]] = []

    def record_warning(message: str, *, surface: WarningSurface = "runtime_toolbar") -> None:
        warnings_recorded.append((message, surface))

    missing_cwd = tmp_path / "missing-cwd"
    context = Context(
        config=Settings(shell_execution=ShellSettings(enable_read_text_file=True)),
    )
    controller = McpShellController(
        name="standalone",
        config=AgentConfig(name="standalone", shell=False, cwd=missing_cwd),
        context=context,
        logger=get_logger("test.standalone_shell_controller"),
        host=_StandaloneRuntimeHost(),
        record_warning=record_warning,
    )

    assert controller.needs_initial_activation(skills_configured=False) is False
    assert controller.shell_runtime is None
    assert controller.shell_runtime_enabled is False
    assert controller.has_filesystem_read_text_file_tool is False

    controller.allow_shell_notice = True
    with patch.object(console.console, "print") as mock_print:
        controller.ensure_for_skills(external_runtime=None, canonical_ptc=False)
        controller.ensure_for_skills(external_runtime=None, canonical_ptc=False)

    assert controller.shell_runtime_enabled is True
    assert controller.shell_runtime is not None
    assert controller.shell_access_modes == ("skills",)
    assert controller.notice_emitted is True
    mock_print.assert_called_once()
    assert len(warnings_recorded) == 1
    assert warnings_recorded[0][1] == "startup_once"
    assert controller.has_filesystem_read_text_file_tool is True

    llm = ModelFactory.create_factory("gpt-5.2")(agent=None)
    controller.configure_for_llm(llm, canonical_ptc=False)
    assert "apply_patch" in controller.filesystem_tool_names()

    controller.configure_for_llm(llm, canonical_ptc=True)
    assert "write_text_file" in controller.filesystem_tool_names()
    assert "apply_patch" not in controller.filesystem_tool_names()

    await controller.close()


@pytest.mark.asyncio
async def test_mcp_agent_shell_seams_reflect_controller_owned_state(tmp_path: Path) -> None:
    agent = McpAgent(
        config=AgentConfig(name="seam-check", servers=[], shell=False, cwd=tmp_path),
        context=Context(config=Settings()),
    )
    try:
        assert agent.shell_runtime_enabled is False
        assert agent.shell_runtime is None
        assert agent._shell.shell_runtime is None

        agent.enable_shell(tmp_path, access_mode="direct")
        assert agent.shell_runtime_enabled is True
        assert agent.shell_runtime is agent._shell.shell_runtime
        assert agent.shell_access_modes == ("direct",)
        assert agent.has_filesystem_read_text_file_tool is True
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_mcp_agent_boundary_overrides_reach_shell_runtime(tmp_path: Path) -> None:
    agent = McpAgent(
        config=AgentConfig(name="override-seams", servers=[], shell=False, cwd=tmp_path),
        context=Context(config=Settings()),
    )
    try:
        agent._current_shell_session_id = cast("Any", lambda: "overridden-session")
        agent._model_tool_output_byte_limit = cast("Any", lambda _llm=None: 1234)

        agent.enable_shell(tmp_path, access_mode="direct")
        shell_runtime = agent.shell_runtime
        assert shell_runtime is not None
        assert shell_runtime._durable_bridge.session_id_provider is not None
        assert shell_runtime._durable_bridge.session_id_provider() == "overridden-session"
        assert shell_runtime.output_byte_limit == DEFAULT_TERMINAL_OUTPUT_BYTE_LIMIT

        await agent.attach_llm(ModelFactory.create_factory("gpt-5.2"))
        assert shell_runtime.output_byte_limit == 1234
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_mcp_agent_subclass_boundary_overrides_reach_shell_runtime(tmp_path: Path) -> None:
    class _OverriddenMcpAgent(McpAgent):
        def __init__(self, *, config: AgentConfig, context: Context) -> None:
            super().__init__(config=config, context=context)
            self.cap = 2345

        def _current_shell_session_id(self) -> str | None:
            return "subclass-session"

        def _model_tool_output_byte_limit(
            self,
            llm: FastAgentLLMProtocol | None = None,
        ) -> int:
            del llm
            return self.cap

    agent = _OverriddenMcpAgent(
        config=AgentConfig(name="subclass-seams", servers=[], shell=True, cwd=tmp_path),
        context=Context(config=Settings()),
    )
    try:
        shell_runtime = agent.shell_runtime
        assert shell_runtime is not None
        assert shell_runtime._durable_bridge.session_id_provider is not None
        assert shell_runtime._durable_bridge.session_id_provider() == "subclass-session"
        assert shell_runtime.output_byte_limit == DEFAULT_TERMINAL_OUTPUT_BYTE_LIMIT

        await agent.attach_llm(ModelFactory.create_factory("gpt-5.2"))
        assert shell_runtime.output_byte_limit == 2345
    finally:
        await agent.shutdown()
