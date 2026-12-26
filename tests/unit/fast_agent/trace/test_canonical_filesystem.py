"""Filesystem semantics must come from real implementations, not names or summaries."""

from __future__ import annotations

import logging
import os
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock

import pytest
from mcp_types import CallToolRequest, CallToolRequestParams

from fast_agent import trace
from fast_agent.acp.filesystem_runtime import ACPFilesystemRuntime
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.agents.tool_agent import ToolAgent
from fast_agent.mcp.tool_permission_handler import ToolPermissionResult
from fast_agent.tools.environment_filesystem_runtime import EnvironmentFilesystemRuntime
from fast_agent.tools.local_filesystem_runtime import LocalFilesystemRuntime
from fast_agent.types import PromptMessageExtended
from tests.unit.fast_agent.tools.test_environment_filesystem_runtime import FakeEnvironment
from tests.unit.fast_agent.trace.test_actions import _agent
from tests.unit.fast_agent.trace.test_atif_runtime import _rows

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.tools.filesystem_runtime_protocol import FilesystemRuntime

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


async def _run(
    tmp_path: Path,
    runtime: FilesystemRuntime | ToolAgent,
    *calls: tuple[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    if isinstance(runtime, ToolAgent):
        agent = runtime
    else:
        agent = _agent(McpAgent)
        assert isinstance(agent, McpAgent)
        agent.set_filesystem_runtime(runtime)
    output = tmp_path / "files.atif.jsonl"
    try:
        async with trace.capture_run(output, agent_name=agent.name):
            for i, (name, arguments) in enumerate(calls):
                request = PromptMessageExtended(
                    role="assistant",
                    content=[],
                    tool_calls={
                        str(i): CallToolRequest(
                            params=CallToolRequestParams(name=name, arguments=arguments)
                        )
                    },
                )
                trace.model_returned(request)
                await agent.run_tools(request)
    finally:
        await agent.shutdown()
    return [action for step in _rows(output, "step") for action in step["actions"]]


@pytest.fixture(params=["local", "environment"])
def runtime(request: pytest.FixtureRequest, tmp_path: Path) -> FilesystemRuntime:
    if request.param == "local":
        return LocalFilesystemRuntime(
            logging.getLogger(__name__), tmp_path, enable_edit_file=True, enable_apply_patch=True
        )
    return EnvironmentFilesystemRuntime(
        FakeEnvironment(), enable_edit_file=True, enable_apply_patch=True
    )


async def test_read_write_edit_evidence(tmp_path: Path, runtime: FilesystemRuntime) -> None:
    create, edit, read, write, failed = await _run(
        tmp_path,
        runtime,
        ("edit_file", {"path": "SKILL.md", "new_string": "one\ntwo\nthree"}),
        ("edit_file", {"path": "SKILL.md", "old_string": "two", "new_string": "TWO"}),
        ("read_text_file", {"path": " SKILL.md ", "line": 2, "limit": 2}),
        ("write_text_file", {"path": "SKILL.md", "content": "replacement"}),
        ("edit_file", {"path": "SKILL.md", "new_string": "not created"}),
    )
    target = {"path": "SKILL.md", "scope": "workspace"}
    assert create["canonical"]["file_write"] == {**target, "operation": "create"}
    assert edit["canonical"]["file_write"] == {**target, "operation": "edit"}
    assert read["canonical"] == {
        "type": "file_read",
        "file_read": {**target, "line_start": 2, "line_end": 3},
    }
    assert read["output"][0]["text"] == "TWO\nthree"
    assert write["canonical"] == {"type": "file_write", "file_write": target}
    assert failed["errored"] and failed["canonical"]["file_write"] == target


async def test_ordered_patch_has_no_staging_paths_or_payloads(
    tmp_path: Path, runtime: FilesystemRuntime
) -> None:
    patch = """*** Begin Patch
*** Update File: a
*** Move to: b
@@
-before
+after
*** Delete File: old
*** Add File: new
+payload
*** Update File: new
@@
-payload
+replaced
*** End Patch"""
    _, _, batch, single = await _run(
        tmp_path,
        runtime,
        ("write_text_file", {"path": "a", "content": "before\n"}),
        ("write_text_file", {"path": "old", "content": ""}),
        ("apply_patch", {"input": patch}),
        ("apply_patch", {"input": "*** Begin Patch\n*** Delete File: b\n*** End Patch"}),
    )
    assert not batch.get("errored")
    canonical = batch["canonical"]
    assert canonical["type"] == "multi"
    move, delete, add, update = canonical["multi"]["actions"]
    assert move["file_move"] == {"source": "a", "destination": "b", "scope": "workspace"}
    assert delete["file_delete"] == {"path": "old", "scope": "workspace"}
    assert add["file_write"] == {"path": "new", "scope": "workspace"}
    assert update["file_write"] == {"path": "new", "operation": "edit", "scope": "workspace"}
    assert single["canonical"] == {
        "type": "file_delete",
        "file_delete": {"path": "b", "scope": "workspace"},
    }


async def test_invalid_or_unapplied_operations(tmp_path: Path, runtime: FilesystemRuntime) -> None:
    actions = await _run(
        tmp_path,
        runtime,
        ("read_text_file", {"path": "missing", "line": 0}),
        ("apply_patch", {"input": "invalid"}),
        ("apply_patch", {"input": "*** Begin Patch\n*** Delete File: missing\n*** End Patch"}),
    )
    for action in actions:
        assert action["errored"]
        assert "canonical" not in action


@pytest.mark.skipif(os.name != "posix", reason="Requires directory symlinks")
async def test_local_workspace_links(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    (work / "inside").write_text("here")
    alias = tmp_path / "alias"
    alias.symlink_to(work)
    (work / "outside").symlink_to(tmp_path)
    runtime = LocalFilesystemRuntime(logging.getLogger(__name__), alias, enable_apply_patch=True)
    read, patch = await _run(
        tmp_path,
        runtime,
        ("read_text_file", {"path": str(alias / "inside")}),
        (
            "apply_patch",
            {"input": "*** Begin Patch\n*** Add File: outside/a\n+text\n*** End Patch"},
        ),
    )
    assert read["canonical"]["file_read"]["scope"] == "workspace"
    assert (tmp_path / "a").is_file()
    assert patch["canonical"]["file_write"]["scope"] == "computer"


async def test_resolved_scope_and_line_limits(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    (tmp_path / "other").write_text("outside")
    runtime = LocalFilesystemRuntime(logging.getLogger(__name__), work)
    limited, overflow = await _run(
        tmp_path,
        runtime,
        ("read_text_file", {"path": "../other", "limit": 1}),
        ("read_text_file", {"path": "../other", "line": 2**31, "limit": 1}),
    )
    outside = {"scope": "computer", "path": "../other"}
    assert limited["canonical"]["file_read"] == {**outside, "line_start": 1, "line_end": 1}
    assert overflow["canonical"]["file_read"] == outside


async def test_failed_remote_sync_does_not_claim_staged_changes(tmp_path: Path) -> None:
    class ReadOnlyEnvironment(FakeEnvironment):
        async def write_text(self, path: str, content: str) -> None:
            raise PermissionError

    env = ReadOnlyEnvironment()
    env.files["/other/a"] = "before"
    runtime = EnvironmentFilesystemRuntime(env, enable_edit_file=True, enable_apply_patch=True)
    edit, patch = await _run(
        tmp_path,
        runtime,
        ("edit_file", {"path": "/other/a", "old_string": "before", "new_string": "after"}),
        ("apply_patch", {"input": "*** Begin Patch\n*** Add File: new\n+text\n*** End Patch"}),
    )
    assert edit["errored"] and edit["canonical"]["file_write"] == {
        "scope": "computer",
        "path": "/other/a",
    }
    assert patch["errored"] and "canonical" not in patch


async def test_acp_authorization_and_internal_diff_read(tmp_path: Path) -> None:
    connection = AsyncMock()
    connection.read_text_file.return_value = SimpleNamespace(content="")
    permissions = AsyncMock()
    permissions.check_permission.side_effect = [
        ToolPermissionResult(allowed=False, error_message="denied"),
        ToolPermissionResult.allow(),
        ToolPermissionResult.allow(),
    ]
    runtime = ACPFilesystemRuntime(connection, "session", "test", permission_handler=permissions)
    denied, read, write = await _run(
        tmp_path,
        runtime,
        ("read_text_file", {"path": "/client/private"}),
        ("read_text_file", {"path": "/client/file", "line": 5}),
        ("write_text_file", {"path": "/client/file", "content": "new"}),
    )
    assert denied["errored"] and "canonical" not in denied
    assert read["canonical"]["file_read"] == {"path": "/client/file", "line_start": 5}
    assert write["canonical"]["file_write"] == {"path": "/client/file", "operation": "edit"}
    assert connection.read_text_file.await_count == 2


async def test_unrelated_tool_with_builtin_name(tmp_path: Path) -> None:
    def read_text_file(path: str) -> str:
        return "not a filesystem read"

    [action] = await _run(
        tmp_path,
        _agent(ToolAgent, read_text_file),
        ("read_text_file", {"path": "SKILL.md"}),
    )
    assert action["output"][0]["text"] == "not a filesystem read"
    assert "canonical" not in action
