from __future__ import annotations

import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager, contextmanager
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest
from acp.connection import StreamDirection, StreamEvent
from acp.exceptions import RequestError
from acp.schema import (
    ClientCapabilities,
    FileSystemCapabilities,
    Implementation,
    McpServerStdio,
    SystemPrompt,
    TextContentBlock,
)
from acp.stdio import spawn_agent_process
from mcp_types import TextContent

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.mcp.common import create_namespaced_name
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.session import SessionManager
from fast_agent.session import session_manager as session_manager_module
from fast_agent.session.snapshot import SESSION_SNAPSHOT_SCHEMA_VERSION
from tests.support.acp_helpers import get_session_update_type as _get_session_update_type

TEST_DIR = Path(__file__).parent
if str(TEST_DIR) not in sys.path:
    sys.path.append(str(TEST_DIR))

from test_client import TestClient  # noqa: E402

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Generator, Sequence

    from acp.client.connection import ClientSideConnection

    from fast_agent.interfaces import AgentProtocol


pytestmark = pytest.mark.asyncio(loop_scope="module")


def _local_id(address: str) -> str:
    if "/" not in address:
        return address
    version, scope, name, instance = address.split("/")
    assert version == "acp-v9" and len(scope) == 64 and len(instance) == 32
    return name


def _as_object_dict(value: object) -> dict[str, object] | None:
    if not isinstance(value, dict):
        return None
    return {key: item for key, item in value.items() if isinstance(key, str)}


def _persisted_history_files(payload: dict[str, object]) -> list[str]:
    history_files = payload.get("history_files")
    if isinstance(history_files, list):
        return [item for item in history_files if isinstance(item, str)]

    continuation = _as_object_dict(payload.get("continuation"))
    if continuation is None:
        return []
    agents = _as_object_dict(continuation.get("agents"))
    if agents is None:
        return []

    selected: list[str] = []
    for agent_payload in agents.values():
        agent_entry = _as_object_dict(agent_payload)
        if agent_entry is None:
            continue
        history_file = agent_entry.get("history_file")
        if isinstance(history_file, str) and history_file not in selected:
            selected.append(history_file)
    return selected


CONFIG_PATH = TEST_DIR / "fastagent.config.yaml"


def _serve_cmd(
    *,
    name: str | None = None,
    agent_cards: Sequence[Path] = (),
    config_path: Path = CONFIG_PATH,
) -> list[str]:
    """Build the ``fast-agent serve`` ACP command for a passthrough-model server."""
    cmd = [
        sys.executable,
        "-m",
        "fast_agent.cli",
        "serve",
        "--config-path",
        str(config_path),
        "--transport",
        "acp",
        "--model",
        "passthrough",
    ]
    for card in agent_cards:
        cmd.extend(["--agent-cards", str(card)])
    if name is not None:
        cmd.extend(["--name", name])
    return cmd


@asynccontextmanager
async def _connected_agent(
    cmd: Sequence[str], **spawn_kwargs: Any
) -> AsyncGenerator[tuple[ClientSideConnection, TestClient]]:
    """Spawn the ACP server and yield an initialized connection plus its recording client."""
    client = TestClient()
    async with spawn_agent_process(lambda _: client, *cmd, **spawn_kwargs) as (
        connection,
        _process,
    ):
        await _initialize_connection(connection)
        yield connection, client


@contextmanager
def _seeded_session_store(
    cwd: Path, home: Path | str, *, export_home: bool = False, legacy: bool = False
) -> Generator[SessionManager]:
    """Yield a SessionManager rooted at ``cwd`` for seeding sessions before the server starts."""
    original_cwd = Path.cwd()
    original_home = os.environ.get("FAST_AGENT_HOME")
    if export_home:
        os.environ["FAST_AGENT_HOME"] = str(home)
    os.chdir(cwd)
    session_manager_module._session_manager = None
    manager = None
    try:
        manager = SessionManager(cwd=cwd, home_override=home, session_format=8 if legacy else None)
        yield manager
    finally:
        if manager is not None:
            manager.close()
        session_manager_module._session_manager = None
        os.chdir(original_cwd)
        if export_home:
            if original_home is None:
                os.environ.pop("FAST_AGENT_HOME", None)
            else:
                os.environ["FAST_AGENT_HOME"] = original_home


def _write_agent_card(cards_dir: Path, name: str, *, default: bool = False) -> Path:
    cards_dir.mkdir(exist_ok=True)
    card = cards_dir / f"{name}.md"
    default_line = "default: true\n" if default else ""
    card.write_text(
        f"---\ntype: agent\nname: {name}\n{default_line}model: passthrough\n"
        f"instruction: {name.capitalize()} agent.\n---\n"
    )
    return card


class _AlphaHistoryAgent:
    """Minimal agent shape accepted by ``Session.save_history``."""

    def __init__(self, message_history: list[PromptMessageExtended]) -> None:
        self.name = "alpha"
        self.instruction = "Alpha agent."
        self.config = AgentConfig("alpha", instruction=self.instruction, model="passthrough")
        self.llm = None
        self.usage_accumulator = None
        self.message_history = message_history


@pytest.mark.integration
async def test_new_session_requires_initialize_on_the_same_connection(tmp_path: Path) -> None:
    client = TestClient()
    cmd = _serve_cmd(name="fast-agent-acp-handshake-test")
    async with spawn_agent_process(lambda _: client, *cmd, cwd=tmp_path) as (connection, _):
        with pytest.raises(RequestError) as exc_info:
            await connection.new_session(mcp_servers=[], cwd=str(tmp_path))
        assert exc_info.value.code == -32600

        await _initialize_connection(connection)
        session = await connection.new_session(mcp_servers=[], cwd=str(tmp_path))
        assert session.session_id


@pytest.mark.integration
async def test_acp_new_session_response_precedes_its_available_commands(tmp_path: Path) -> None:
    incoming: list[dict[str, Any]] = []
    commands_received = asyncio.Event()

    def observe(event: StreamEvent) -> None:
        if event.direction is not StreamDirection.INCOMING:
            return
        incoming.append(event.message)
        command_updates = [
            message
            for message in incoming
            if message.get("method") == "session/update"
            and message["params"]["update"]["sessionUpdate"] == "available_commands_update"
        ]
        if len(command_updates) >= 2:
            commands_received.set()

    cmd = _serve_cmd(name="fast-agent-acp-session-command-order")
    async with _connected_agent(cmd, cwd=tmp_path, observers=[observe]) as (connection, _):
        first, second = await asyncio.gather(
            connection.new_session(cwd=str(tmp_path), mcp_servers=[]),
            connection.new_session(cwd=str(tmp_path), mcp_servers=[]),
        )
        await asyncio.wait_for(commands_received.wait(), timeout=5)

    for session in (first, second):
        response_index = next(
            i
            for i, frame in enumerate(incoming)
            if frame.get("result", {}).get("sessionId") == session.session_id
        )
        [commands_index] = [
            i
            for i, frame in enumerate(incoming)
            if frame.get("method") == "session/update"
            and frame["params"]["sessionId"] == session.session_id
            and frame["params"]["update"]["sessionUpdate"] == "available_commands_update"
        ]
        assert response_index < commands_index


@pytest.mark.integration
@pytest.mark.skipif(os.name != "posix", reason="POSIX journal")
async def test_default_acp_journal_reopens_without_claiming_v8_ids(tmp_path: Path) -> None:
    home = tmp_path / "home"
    cwd = str(tmp_path)
    cmd = [*_serve_cmd(), "--home", str(home)]
    async with _connected_agent(cmd, cwd=tmp_path) as (connection, _):
        address = (await connection.new_session(cwd=cwd, mcp_servers=[])).session_id
        await connection.prompt(session_id=address, prompt=[TextContentBlock(text="journal turn")])

    name = _local_id(address)
    journal = home / "sessions-v9" / name
    assert json.loads((journal / "session.json").read_bytes())["version"] == 9
    assert not list(journal.glob("history_*.json"))
    assert not (home / "sessions").exists()
    with _seeded_session_store(tmp_path, home, legacy=True) as manager:
        manager.create_session_with_id(name).set_title("Legacy session")

    async with _connected_agent(cmd, cwd=tmp_path) as (connection, client):
        [listed] = (await connection.list_sessions(cwd=cwd)).sessions
        assert listed.session_id == address
        with pytest.raises(RequestError) as exc:
            await connection.load_session(session_id=name, cwd=cwd, mcp_servers=[])
        assert exc.value.code == -32002
        await connection.load_session(session_id=address, cwd=cwd, mcp_servers=[])
        assert "journal turn" in str(client.notifications)
        assert all(note["session_id"] == address for note in client.notifications)

    async with _connected_agent(cmd, cwd=tmp_path, env={"FAST_AGENT_SESSION_FORMAT": "8"}) as (
        connection,
        _,
    ):
        [legacy] = (await connection.list_sessions(cwd=cwd)).sessions
        assert legacy.session_id == name and legacy.title == "Legacy session"
        with pytest.raises(RequestError) as exc:
            await connection.resume_session(session_id=address, cwd=cwd, mcp_servers=[])
        assert exc.value.code == -32002


@pytest.mark.integration
@pytest.mark.skipif(os.name != "posix", reason="POSIX journal")
async def test_live_acp_journal_rejects_a_second_writer(tmp_path: Path) -> None:
    cmd = _serve_cmd()
    cwd = str(tmp_path)
    async with _connected_agent(cmd, cwd=tmp_path) as (owner, _):
        address = (await owner.new_session(cwd=cwd, mcp_servers=[])).session_id
        assert address.startswith("acp-v9/")
        await owner.prompt(session_id=address, prompt=[TextContentBlock(text="owner prompt")])
        async with _connected_agent(cmd, cwd=tmp_path) as (contender, client):
            with pytest.raises(RequestError) as exc:
                await contender.resume_session(session_id=address, cwd=cwd, mcp_servers=[])
            assert exc.value.code == -31900
            assert exc.value.data and exc.value.data["sessionId"] == address
            assert client.notifications == []
        await owner.prompt(session_id=address, prompt=[TextContentBlock(text="continued")])


@pytest.mark.integration
async def test_acp_prompt_saves_v8_session_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    cmd = _serve_cmd(name="fast-agent-acp-session-test")

    async with _connected_agent(cmd, env={"FAST_AGENT_SESSION_FORMAT": "8"}) as (
        connection,
        client,
    ):
        session_response = await connection.new_session(mcp_servers=[], cwd=str(tmp_path))
        prompt_text = "session history integration test"
        await connection.prompt(
            session_id=session_response.session_id,
            prompt=[TextContentBlock(text=prompt_text)],
        )
        await _wait_for_session_info_update(client, session_response.session_id)

    sessions_root = tmp_path / ".fast-agent" / "sessions"
    assert sessions_root.exists()
    assert not list((sessions_root / ".locks").glob("*.owner.json"))
    session_dirs = [
        path
        for path in sessions_root.iterdir()
        if path.is_dir() and (path / "session.json").exists()
    ]
    assert len(session_dirs) == 1
    session_dir = session_dirs[0]
    session_meta_path = session_dir / "session.json"
    assert session_meta_path.exists()
    metadata = json.loads(session_meta_path.read_text())
    assert metadata["schema_version"] == SESSION_SNAPSHOT_SCHEMA_VERSION
    active_agent = metadata["continuation"]["active_agent"]
    assert isinstance(active_agent, str)
    assert active_agent
    active_agent_payload = metadata["continuation"]["agents"][active_agent]
    assert active_agent_payload["resolved_prompt"]
    assert active_agent_payload["model"] == "passthrough"
    assert active_agent_payload["provider"] == "fast-agent"
    assert isinstance(active_agent_payload["request_settings"], dict)
    assert metadata["continuation"]["lineage"]["acp_session_id"] == session_response.session_id
    history_files = _persisted_history_files(metadata)
    assert history_files
    for filename in history_files:
        assert (session_dir / filename).exists()

    info_updates = [
        note["update"]
        for note in client.notifications
        if note["session_id"] == session_response.session_id
        and _get_session_update_type(note["update"]) == "session_info_update"
    ]
    assert info_updates
    assert _get_update_title(info_updates[-1]) == prompt_text


@pytest.mark.integration
async def test_acp_prompt_saves_session_history_in_workspace_store_for_session_cwd(
    tmp_path: Path,
) -> None:
    server_cwd = tmp_path / "server"
    session_cwd = tmp_path / "workspace"
    server_cwd.mkdir()
    session_cwd.mkdir()

    cmd = _serve_cmd(name="fast-agent-acp-session-cwd-test")

    async with _connected_agent(cmd, cwd=server_cwd) as (connection, client):
        session_response = await connection.new_session(
            mcp_servers=[],
            cwd=str(session_cwd),
        )
        await connection.prompt(
            session_id=session_response.session_id,
            prompt=[TextContentBlock(text="persist under request cwd")],
        )
        await _wait_for_session_info_update(client, session_response.session_id)
        listed = await connection.list_sessions(cwd=str(session_cwd))

    with _seeded_session_store(session_cwd, ".fast-agent") as manager:
        [stored] = manager.list_sessions()
        assert stored.session_id == _local_id(session_response.session_id)
        assert stored.snapshot.continuation.cwd == str(session_cwd.resolve())
    assert any(info.session_id == session_response.session_id for info in listed.sessions)


@pytest.mark.integration
async def test_acp_prompt_saves_session_history_in_configured_home(
    tmp_path: Path,
) -> None:
    server_cwd = tmp_path / "server"
    session_cwd = tmp_path / "workspace"
    server_cwd.mkdir()
    session_cwd.mkdir()

    config_path = tmp_path / "fastagent.config.yaml"
    config_path.write_text(
        (TEST_DIR / "fastagent.config.yaml").read_text() + '\nhome: ".custom-fast-agent"\n'
    )

    cmd = _serve_cmd(name="fast-agent-acp-session-custom-env", config_path=config_path)

    async with _connected_agent(cmd, cwd=server_cwd) as (connection, client):
        session_response = await connection.new_session(
            mcp_servers=[],
            cwd=str(session_cwd),
        )
        await connection.prompt(
            session_id=session_response.session_id,
            prompt=[TextContentBlock(text="persist under configured env dir")],
        )
        await _wait_for_session_info_update(client, session_response.session_id)
        listed = await connection.list_sessions(cwd=str(session_cwd))

    with _seeded_session_store(session_cwd, ".custom-fast-agent") as manager:
        [stored] = manager.list_sessions()
        assert stored.session_id == _local_id(session_response.session_id)
        assert stored.snapshot.continuation.cwd == str(session_cwd.resolve())
    assert not list((session_cwd / ".fast-agent").glob("sessions*/*/session.json"))
    assert any(info.session_id == session_response.session_id for info in listed.sessions)


@pytest.mark.integration
async def test_acp_session_title_command_emits_info_update(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    cmd = _serve_cmd(name="fast-agent-acp-session-title")

    async with _connected_agent(cmd) as (connection, client):
        session_response = await connection.new_session(mcp_servers=[], cwd=str(tmp_path))
        title = "ACP session title"
        await connection.prompt(
            session_id=session_response.session_id,
            prompt=[TextContentBlock(text=f"/session title {title}")],
        )
        await _wait_for_session_info_update(client, session_response.session_id)

    updates = [
        note["update"]
        for note in client.notifications
        if note["session_id"] == session_response.session_id
        and _get_session_update_type(note["update"]) == "session_info_update"
    ]
    assert updates
    assert _get_update_title(updates[-1]) == title


@pytest.mark.integration
async def test_acp_prompt_emits_session_info_update_when_only_updated_at_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    cmd = _serve_cmd(name="fast-agent-acp-session-updated-at")

    async with _connected_agent(cmd) as (connection, client):
        session_response = await connection.new_session(mcp_servers=[], cwd=str(tmp_path))
        await connection.prompt(
            session_id=session_response.session_id,
            prompt=[TextContentBlock(text="first prompt title seed")],
        )
        await _wait_for_session_info_update(client, session_response.session_id)
        first_count = len(
            [
                note
                for note in client.notifications
                if note["session_id"] == session_response.session_id
                and _get_session_update_type(note["update"]) == "session_info_update"
            ]
        )

        await connection.prompt(
            session_id=session_response.session_id,
            prompt=[TextContentBlock(text="second prompt keeps same title")],
        )

        loop = asyncio.get_running_loop()
        deadline = loop.time() + 2.0
        while loop.time() < deadline:
            update_count = len(
                [
                    note
                    for note in client.notifications
                    if note["session_id"] == session_response.session_id
                    and _get_session_update_type(note["update"]) == "session_info_update"
                ]
            )
            if update_count > first_count:
                break
            await asyncio.sleep(0.05)
        else:
            raise AssertionError("Expected a second session_info_update after follow-up prompt")


@pytest.mark.integration
@pytest.mark.parametrize("version", [8, 9])
async def test_acp_session_resume_emits_current_mode_update(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    version: int,
) -> None:
    if version == 9 and os.name != "posix":
        pytest.skip("POSIX journal")
    monkeypatch.setenv("FAST_AGENT_SESSION_FORMAT", str(version))
    alpha_card = _write_agent_card(tmp_path / "cards", "alpha")
    beta_card = _write_agent_card(tmp_path / "cards", "beta", default=True)

    home = tmp_path / ".fast-agent"
    with _seeded_session_store(tmp_path, home, export_home=True) as manager:
        session = manager.create_session()
        history_message = PromptMessageExtended(
            role="user",
            content=[TextContent(type="text", text="resume me")],
        )

        await session.save_history(cast("AgentProtocol", _AlphaHistoryAgent([history_message])))

    assert session is not None

    cmd = _serve_cmd(agent_cards=(alpha_card, beta_card))

    env = {"FAST_AGENT_HOME": str(home), "FAST_AGENT_SESSION_FORMAT": str(version)}
    async with _connected_agent(cmd, cwd=tmp_path, env=env) as (connection, client):
        if version == 8:
            # Legacy ACP permits importing a saved checkpoint into another tab.
            address = (await connection.new_session(mcp_servers=[], cwd=str(tmp_path))).session_id
        else:
            # A v9 attachment owns exactly one journal. Open it via ACP, switch
            # to beta, then ask the slash command to restore the persisted mode.
            [listed] = (await connection.list_sessions(cwd=str(tmp_path))).sessions
            address = listed.session_id
            assert _local_id(address) == session.session_id
            await connection.load_session(session_id=address, cwd=str(tmp_path), mcp_servers=[])
            await connection.set_session_mode(session_id=address, mode_id="beta")
            client.notifications.clear()
        await connection.prompt(
            session_id=address,
            prompt=[TextContentBlock(text=f"/session resume {session.session_id}")],
        )

    mode_updates = [
        note["update"]
        for note in client.notifications
        if getattr(note["update"], "session_update", None) == "current_mode_update"
    ]
    assert mode_updates
    assert mode_updates[-1].current_mode_id == "alpha"


@pytest.mark.integration
async def test_acp_session_list_returns_saved_sessions(
    tmp_path: Path,
) -> None:
    home = tmp_path / ".fast-agent"
    with _seeded_session_store(tmp_path, home, export_home=True) as manager:
        session = manager.create_session(
            metadata={"title": "ACP list test", "cwd": str(tmp_path.resolve())}
        )

    cmd = _serve_cmd(name="fast-agent-acp-session-list")

    async with _connected_agent(cmd, cwd=tmp_path, env={"FAST_AGENT_HOME": str(home)}) as (
        connection,
        client,
    ):
        response = await connection.list_sessions(cwd=str(tmp_path))

    assert response.sessions
    assert session is not None
    matching = [
        info for info in response.sessions if _local_id(info.session_id) == session.session_id
    ]
    assert matching
    assert matching[0].title == "ACP list test"
    assert Path(matching[0].cwd) == tmp_path.resolve()


@pytest.mark.integration
async def test_acp_session_list_reads_workspace_scoped_sessions_when_server_runs_elsewhere(
    tmp_path: Path,
) -> None:
    server_cwd = tmp_path / "server"
    session_cwd = tmp_path / "workspace"
    server_cwd.mkdir()
    session_cwd.mkdir()

    with _seeded_session_store(session_cwd, ".fast-agent") as manager:
        session = manager.create_session(metadata={"title": "Workspace scoped list"})

    cmd = _serve_cmd(name="fast-agent-acp-session-list-workspace-scope")

    async with _connected_agent(cmd, cwd=server_cwd) as (connection, client):
        response = await connection.list_sessions(cwd=str(session_cwd))

    assert response.sessions
    assert session is not None
    matching = [
        info for info in response.sessions if _local_id(info.session_id) == session.session_id
    ]
    assert matching
    assert matching[0].title == "Workspace scoped list"
    assert Path(matching[0].cwd) == session_cwd.resolve()


@pytest.mark.integration
async def test_acp_list_sessions_includes_only_known_workspace_stores(tmp_path: Path) -> None:
    launch = tmp_path / "launch"
    workspace_a = tmp_path / "a"
    workspace_b = tmp_path / "b"
    unknown = tmp_path / "unknown"
    for folder in (launch, workspace_a, workspace_b, unknown):
        folder.mkdir()
    cmd = _serve_cmd(name="fast-agent-acp-workspace-discovery")

    async with _connected_agent(cmd, cwd=launch) as (connection, _):
        hidden_session = await connection.new_session(cwd=str(unknown), mcp_servers=[])
        await connection.prompt(
            session_id=hidden_session.session_id,
            prompt=[TextContentBlock(text="unknown workspace")],
        )
    with _seeded_session_store(unknown, ".fast-agent") as manager:
        [stored] = manager.list_sessions()
        assert stored.session_id == _local_id(hidden_session.session_id)

    async with _connected_agent(cmd, cwd=launch) as (connection, _):
        expected = {}
        for workspace in (workspace_a, workspace_b):
            session = await connection.new_session(cwd=str(workspace), mcp_servers=[])
            await connection.prompt(
                session_id=session.session_id, prompt=[TextContentBlock(text=workspace.name)]
            )
            expected[session.session_id] = str(workspace)

        listed = await connection.list_sessions()
        assert {session.session_id: session.cwd for session in listed.sessions} == expected

        filtered = await connection.list_sessions(cwd=str(workspace_b))
        assert {session.cwd for session in filtered.sessions} == {str(workspace_b)}


@pytest.mark.integration
async def test_acp_load_session_streams_history(
    tmp_path: Path,
) -> None:
    alpha_card = _write_agent_card(tmp_path / "cards", "alpha", default=True)

    home = tmp_path / ".fast-agent"
    with _seeded_session_store(tmp_path, home, export_home=True) as manager:
        session = manager.create_session(metadata={"title": "History load"})
        history_messages = [
            PromptMessageExtended(
                role="user",
                content=[TextContent(type="text", text="hello")],
            ),
            PromptMessageExtended(
                role="assistant",
                content=[TextContent(type="text", text="hi")],
            ),
        ]

        await session.save_history(cast("AgentProtocol", _AlphaHistoryAgent(history_messages)))

    cmd = _serve_cmd(agent_cards=(alpha_card,))

    async with _connected_agent(cmd, cwd=tmp_path, env={"FAST_AGENT_HOME": str(home)}) as (
        connection,
        client,
    ):
        [listed] = (await connection.list_sessions(cwd=str(tmp_path))).sessions
        assert session.session_id == _local_id(listed.session_id)
        await connection.load_session(
            session_id=listed.session_id,
            cwd=str(tmp_path),
            mcp_servers=[],
        )

    updates = [
        note["update"] for note in client.notifications if note["session_id"] == listed.session_id
    ]
    update_types = [_get_session_update_type(update) for update in updates]
    assert "user_message_chunk" in update_types
    assert "agent_message_chunk" in update_types

    user_texts = [
        _get_update_text(update)
        for update in updates
        if _get_session_update_type(update) == "user_message_chunk"
    ]
    agent_texts = [
        _get_update_text(update)
        for update in updates
        if _get_session_update_type(update) == "agent_message_chunk"
    ]
    assert "hello" in user_texts
    assert "hi" in agent_texts


@pytest.mark.integration
async def test_acp_load_replays_tool_turn_after_restart_but_resume_does_not(
    tmp_path: Path,
) -> None:
    cmd = [
        *_serve_cmd(name="fast-agent-acp-restore-tool-turn"),
        "--acp-client-tools",
        "--no-permissions",
    ]
    spawn = {"cwd": tmp_path, "env": {"FAST_AGENT_HOME": str(tmp_path / "home")}}
    test_path = str(tmp_path / "editor.txt")
    result_text = "original file from editor"

    async with _connected_agent(cmd, **spawn) as (connection, client):
        client.files[test_path] = result_text
        session = await connection.new_session(cwd=str(tmp_path), mcp_servers=[])
        session_id = session.session_id
        await connection.prompt(
            session_id=session_id,
            prompt=[
                TextContentBlock(text=f'***CALL_TOOL read_text_file {{"path": "{test_path}"}}')
            ],
        )
        assert client.file_reads == [test_path]

    async with _connected_agent(cmd, **spawn) as (connection, client):
        await connection.load_session(session_id=session_id, cwd=str(tmp_path), mcp_servers=[])
        relevant = {"user_message_chunk", "agent_message_chunk", "tool_call", "tool_call_update"}
        history = [
            note["update"]
            for note in client.notifications
            if note["session_id"] == session_id
            and _get_session_update_type(note["update"]) in relevant
        ]
        update_types = [_get_session_update_type(update) for update in history]
        assert update_types[0] == "user_message_chunk"
        assert update_types[-1] == "agent_message_chunk"
        start = update_types.index("tool_call")
        finish = update_types.index("tool_call_update")
        assert start < finish
        assert history[start].tool_call_id == history[finish].tool_call_id
        assert history[finish].status == "completed"
        assert result_text in str(history[finish].content)
        assert client.file_reads == []

    async with _connected_agent(cmd, **spawn) as (connection, client):
        await connection.resume_session(session_id=session_id, cwd=str(tmp_path), mcp_servers=[])
        assert not any(
            _get_session_update_type(note["update"]) in relevant for note in client.notifications
        )
        assert client.file_reads == []
        await connection.prompt(
            session_id=session_id,
            prompt=[TextContentBlock(text="continue after restart")],
        )
        await _wait_for_session_updates(client, session_id)
        assert result_text not in str(client.notifications)

    async with _connected_agent(cmd, **spawn) as (connection, client):
        await connection.load_session(session_id=session_id, cwd=str(tmp_path), mcp_servers=[])
        assert result_text in str(client.notifications)
        assert "continue after restart" in str(client.notifications)
        assert client.file_reads == []


@pytest.mark.integration
@pytest.mark.parametrize("restore_method", ["load_session", "resume_session"])
async def test_acp_rejects_changed_client_mcp_definition_on_live_restore(
    tmp_path: Path, restore_method: str
) -> None:
    server_path = tmp_path / "test_server.py"
    server_path.write_text(
        """
import os
import sys
from pathlib import Path

from fastmcp import FastMCP

marker = sys.argv[1]
Path(f"{marker}.started").touch()
server = FastMCP("ACP restore test")

@server.tool
def identify():
    return f"{marker}:{os.getpid()}"

server.run()
""",
        encoding="utf-8",
    )

    def stdio_server(name: str, marker: str) -> McpServerStdio:
        return McpServerStdio(
            name=name, command=sys.executable, args=[str(server_path), marker], env=[]
        )

    original = stdio_server("existing", "original")
    removed = stdio_server("removed", "removed")
    added = stdio_server("added", "added")
    changed_marker = "replacement-definition-marker"
    changed = stdio_server(original.name, changed_marker)
    cmd = [
        *_serve_cmd(name="fast-agent-acp-mcp-restore"),
        "--home",
        str(tmp_path / "home"),
        "--no-permissions",
    ]

    async def identify(
        connection: ClientSideConnection, client: TestClient, server_name: str
    ) -> str:
        client.notifications.clear()
        tool_name = create_namespaced_name(server_name, "identify")
        response = await connection.prompt(
            session_id=session_id, prompt=[TextContentBlock(text=f"***CALL_TOOL {tool_name} {{}}")]
        )
        assert response.stop_reason == "end_turn"
        updates = [
            note["update"]
            for note in client.notifications
            if note["session_id"] == session_id
            and _get_session_update_type(note["update"]) == "tool_call_update"
            and note["update"].status == "completed"
        ]
        assert len(updates) == 1
        return str(updates[0].raw_output)

    async with _connected_agent(cmd, cwd=tmp_path) as (connection, client):
        session = await connection.new_session(cwd=str(tmp_path), mcp_servers=[original, removed])
        session_id = session.session_id
        original_identity = await identify(connection, client, original.name)
        removed_identity = await identify(connection, client, removed.name)
        assert original_identity.startswith("original:")
        assert removed_identity.startswith("removed:")

        restore = getattr(connection, restore_method)
        with pytest.raises(RequestError) as exc_info:
            await restore(session_id=session_id, cwd=str(tmp_path), mcp_servers=[added, changed])

        assert exc_info.value.code == -32602
        assert isinstance(exc_info.value.data, dict)
        assert exc_info.value.data["field"] == "mcpServers"
        assert exc_info.value.data["serverName"] == original.name
        assert "different name" in exc_info.value.data["reason"]
        assert changed_marker not in str(exc_info.value.data)
        assert not (tmp_path / "added.started").exists()
        assert not (tmp_path / f"{changed_marker}.started").exists()
        assert await identify(connection, client, original.name) == original_identity
        assert await identify(connection, client, removed.name) == removed_identity

        await restore(session_id=session_id, cwd=str(tmp_path), mcp_servers=[original, added])
        assert await identify(connection, client, original.name) == original_identity
        assert (await identify(connection, client, added.name)).startswith("added:")
        removed_tool = create_namespaced_name(removed.name, "identify")
        response = await connection.prompt(
            session_id=session_id,
            prompt=[TextContentBlock(text=f"***CALL_TOOL {removed_tool} {{}}")],
        )
        assert response.stop_reason == "refusal"

    async with _connected_agent(cmd, cwd=tmp_path) as (connection, client):
        restore = getattr(connection, restore_method)
        await restore(session_id=session_id, cwd=str(tmp_path), mcp_servers=[changed])
        assert (await identify(connection, client, original.name)).startswith(f"{changed_marker}:")


@pytest.mark.integration
async def test_acp_restore_reports_unreadable_history_instead_of_success(tmp_path: Path) -> None:
    home = tmp_path / ".fast-agent"
    alpha_card = _write_agent_card(tmp_path / "cards", "alpha", default=True)
    with _seeded_session_store(tmp_path, home, legacy=True) as manager:
        session = manager.create_session(metadata={"title": "Corrupt history"})
        messages = [
            PromptMessageExtended(
                role="user", content=[TextContent(type="text", text="historical user input")]
            )
        ]
        await session.save_history(cast("AgentProtocol", _AlphaHistoryAgent(messages)))
        metadata = json.loads((session.directory / "session.json").read_text())
        [history_name] = _persisted_history_files(metadata)
        (session.directory / history_name).write_text("{ invalid JSON")

    cmd = _serve_cmd(agent_cards=(alpha_card,))
    async with _connected_agent(cmd, cwd=tmp_path, env={"FAST_AGENT_SESSION_FORMAT": "8"}) as (
        connection,
        client,
    ):
        for method in (connection.load_session, connection.resume_session):
            with pytest.raises(RequestError) as exc_info:
                await method(session_id=session.session_id, cwd=str(tmp_path), mcp_servers=[])
            assert exc_info.value.code == -32603

    assert not any(
        _get_session_update_type(note["update"]) in {"user_message_chunk", "agent_message_chunk"}
        for note in client.notifications
    )


@pytest.mark.integration
async def test_acp_load_session_reads_workspace_scoped_session_when_server_runs_elsewhere(
    tmp_path: Path,
) -> None:
    server_cwd = tmp_path / "server"
    session_cwd = tmp_path / "workspace"
    server_cwd.mkdir()
    session_cwd.mkdir()
    alpha_card = _write_agent_card(tmp_path / "cards", "alpha", default=True)

    with _seeded_session_store(session_cwd, ".fast-agent") as manager:
        session = manager.create_session(metadata={"title": "Workspace scoped load"})
        history_messages = [
            PromptMessageExtended(
                role="user",
                content=[TextContent(type="text", text="hello from workspace")],
            ),
            PromptMessageExtended(
                role="assistant",
                content=[TextContent(type="text", text="hi from workspace")],
            ),
        ]

        await session.save_history(cast("AgentProtocol", _AlphaHistoryAgent(history_messages)))

    cmd = _serve_cmd(name="fast-agent-acp-session-load-workspace-scope", agent_cards=(alpha_card,))

    async with _connected_agent(cmd, cwd=server_cwd) as (connection, client):
        [listed] = (await connection.list_sessions(cwd=str(session_cwd))).sessions
        assert session.session_id == _local_id(listed.session_id)
        await connection.load_session(
            session_id=listed.session_id,
            cwd=str(session_cwd),
            mcp_servers=[],
        )
        await _wait_for_session_updates(client, listed.session_id)

    updates = [
        note["update"] for note in client.notifications if note["session_id"] == listed.session_id
    ]
    user_texts = [
        _get_update_text(update)
        for update in updates
        if _get_session_update_type(update) == "user_message_chunk"
    ]
    agent_texts = [
        _get_update_text(update)
        for update in updates
        if _get_session_update_type(update) == "agent_message_chunk"
    ]
    assert "hello from workspace" in user_texts
    assert "hi from workspace" in agent_texts


@pytest.mark.integration
async def test_acp_missing_session_errors_agree_on_wire(tmp_path: Path) -> None:
    cmd = _serve_cmd(name="fast-agent-acp-missing-session")
    missing = "missing-session"
    async with _connected_agent(cmd, cwd=tmp_path) as (connection, _):
        for request in [
            partial(connection.load_session, session_id=missing, cwd=str(tmp_path), mcp_servers=[]),
            partial(
                connection.resume_session, session_id=missing, cwd=str(tmp_path), mcp_servers=[]
            ),
            partial(connection.set_session_mode, session_id=missing, mode_id="default"),
            lambda: connection.prompt(session_id=missing, prompt=[TextContentBlock(text="hello")]),
        ]:
            with pytest.raises(RequestError) as exc_info:
                await request()

            assert exc_info.value.code == -32002
            assert exc_info.value.data == {"sessionId": missing}


@pytest.mark.integration
async def test_acp_lifecycle_rejects_system_prompt_on_wire(tmp_path: Path) -> None:
    cmd = _serve_cmd(name="fast-agent-acp-system-prompt")
    system_prompt = SystemPrompt(mode="append", content=[TextContentBlock(text="ignored")])
    async with _connected_agent(cmd, cwd=tmp_path) as (connection, client):
        params = {"cwd": str(tmp_path), "mcp_servers": [], "system_prompt": system_prompt}
        for request in [
            partial(connection.new_session, **params),
            partial(connection.load_session, session_id="missing-session", **params),
            partial(connection.resume_session, session_id="missing-session", **params),
        ]:
            with pytest.raises(RequestError) as exc_info:
                await request()
            assert exc_info.value.code == -32602
            assert isinstance(exc_info.value.data, dict)
            assert exc_info.value.data["field"] == "systemPrompt"

        assert (await connection.list_sessions()).sessions == []
        assert client.notifications == []


def _get_update_text(update: Any) -> str | None:
    content = update.content if hasattr(update, "content") else None
    if content is None and isinstance(update, dict):
        content = update.get("content")
    if content is None:
        return None
    if hasattr(content, "text"):
        return content.text
    if isinstance(content, dict):
        return content.get("text")
    return None


def _get_update_title(update: Any) -> str | None:
    if hasattr(update, "title"):
        return update.title
    if isinstance(update, dict):
        return update.get("title")
    return None


async def _wait_for_session_updates(
    client: TestClient,
    session_id: str,
    timeout: float = 2.0,
) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if any(
            note["session_id"] == session_id
            and _get_session_update_type(note["update"])
            in {"user_message_chunk", "agent_message_chunk"}
            for note in client.notifications
        ):
            return
        await asyncio.sleep(0.05)
    raise AssertionError("Expected session updates after load_session")


async def _wait_for_session_info_update(
    client: TestClient,
    session_id: str,
    timeout: float = 2.0,
) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        if any(
            note["session_id"] == session_id
            and _get_session_update_type(note["update"]) == "session_info_update"
            for note in client.notifications
        ):
            return
        await asyncio.sleep(0.05)
    raise AssertionError("Expected session_info_update after session title change")


async def _initialize_connection(connection: "ClientSideConnection") -> None:
    await connection.initialize(
        protocol_version=1,
        client_capabilities=ClientCapabilities(
            fs=FileSystemCapabilities(read_text_file=True, write_text_file=True),
            terminal=False,
        ),
        client_info=Implementation(name="pytest-client", version="0.0.1"),
    )
