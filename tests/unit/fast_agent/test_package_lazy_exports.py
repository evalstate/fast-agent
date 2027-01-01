from __future__ import annotations

import importlib
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture(autouse=True)
def restore_fast_agent_import_state() -> Iterator[None]:
    # Reloading a submodule also rebinds it on its parent package. Start with a
    # fresh package tree so those writes cannot leak into later tests.
    original_modules = {
        name: sys.modules.pop(name)
        for name in list(sys.modules)
        if name == "fast_agent" or name.startswith("fast_agent.")
    }
    yield
    for name in list(sys.modules):
        if name == "fast_agent" or name.startswith("fast_agent."):
            del sys.modules[name]
    sys.modules.update(original_modules)


def test_package_import_defers_config_until_public_export_access() -> None:
    fast_agent = importlib.import_module("fast_agent")

    assert "fast_agent.config" not in sys.modules
    assert fast_agent.Settings.__name__ == "Settings"
    assert "fast_agent.config" in sys.modules


def test_package_import_defers_types_until_public_export_access() -> None:
    fast_agent = importlib.import_module("fast_agent")

    assert "fast_agent.types" not in sys.modules
    assert fast_agent.RequestParams.__name__ == "RequestParams"
    assert "fast_agent.types" in sys.modules


def test_a2a_package_import_defers_server_stack() -> None:
    importlib.import_module("fast_agent.a2a")

    assert "fast_agent.a2a.server" not in sys.modules


def test_a2a_connect_import_defers_config() -> None:
    connect = importlib.import_module("fast_agent.a2a.connect")

    assert "fast_agent.config" not in sys.modules
    assert connect.normalize_a2a_transport("jsonrpc") == "JSONRPC"


def test_commands_option_parsing_import_defers_command_runtime() -> None:
    importlib.import_module("fast_agent.commands.option_parsing")

    assert "fast_agent.commands.context" not in sys.modules

    commands = importlib.import_module("fast_agent.commands")
    assert set(commands.__all__) <= set(dir(commands))
    assert commands.CommandContext.__name__ == "CommandContext"
    assert commands.__dict__["CommandContext"] is commands.CommandContext
    assert "fast_agent.commands.context" in sys.modules
    assert all(getattr(commands, name) is not None for name in commands.__all__)
    with pytest.raises(AttributeError):
        commands.missing_export


def test_mcp_connect_targets_import_defers_content_helpers() -> None:
    connect = importlib.import_module("fast_agent.mcp.connect_targets")

    assert "fast_agent.mcp.helpers" not in sys.modules
    assert "fast_agent.mcp.helpers.content_helpers" not in sys.modules
    assert connect.resolve_connect_auth_token("token") == "token"

    mcp = importlib.import_module("fast_agent.mcp")
    assert set(mcp.__all__) <= set(dir(mcp))
    assert mcp.get_text.__name__ == "get_text"
    assert mcp.__dict__["get_text"] is mcp.get_text
    assert "fast_agent.mcp.helpers" in sys.modules
    assert all(getattr(mcp, name) is not None for name in mcp.__all__)
    with pytest.raises(AttributeError):
        mcp.missing_export


@pytest.mark.parametrize(
    "first_module",
    [
        "fast_agent.mcp.prompt_message_extended",
        "fast_agent.mcp.helpers.content_helpers",
        "fast_agent.types",
    ],
)
def test_message_helpers_can_be_imported_in_any_order(first_module: str) -> None:
    importlib.import_module(first_module)
    helpers = importlib.import_module("fast_agent.mcp.helpers.content_helpers")
    types = importlib.import_module("fast_agent.types")
    mcp = importlib.import_module("fast_agent.mcp")
    message = helpers.normalize_to_extended_list("hello")[0]
    assert isinstance(message, types.PromptMessageExtended)
    assert mcp.get_text(message.content[0]) == "hello"
    assert mcp.ensure_multipart_messages([message])[0] is message
    assert types.AgentRequest.from_message(message).message is message


def test_reading_mcp_blocks_does_not_import_message_models() -> None:
    mcp = importlib.import_module("fast_agent.mcp")
    assert mcp.get_text(mcp.text_content("hello")) == "hello"
    helpers = importlib.import_module("fast_agent.mcp.helpers.content_helpers")
    assert helpers.get_text is mcp.get_text
    assert "fast_agent.mcp.prompt_message_extended" not in sys.modules
    assert "fast_agent.types.conversation_summary" not in sys.modules


def test_mcp_auth_context_import_defers_server_auth_stack() -> None:
    context = importlib.import_module("fast_agent.mcp.auth.context")

    assert "fast_agent.mcp.auth.huggingface" not in sys.modules
    assert "fast_agent.mcp.auth.middleware" not in sys.modules

    auth = importlib.import_module("fast_agent.mcp.auth")
    assert set(auth.__all__) <= set(dir(auth))
    assert auth.request_bearer_token is context.request_bearer_token
    assert "fast_agent.mcp.auth.huggingface" not in sys.modules
    assert "fast_agent.mcp.auth.middleware" not in sys.modules

    assert auth.HuggingFaceOAuthOrHubTokenVerifier.__name__ == (
        "HuggingFaceOAuthOrHubTokenVerifier"
    )
    assert auth.HFAuthHeaderMiddleware.__name__ == "HFAuthHeaderMiddleware"
    assert "fast_agent.mcp.auth.huggingface" in sys.modules
    assert "fast_agent.mcp.auth.middleware" in sys.modules


def test_hooks_type_import_defers_hook_runtime() -> None:
    importlib.import_module("fast_agent.hooks.lifecycle_hook_types")

    assert "fast_agent.hooks.compaction" not in sys.modules

    hooks = importlib.import_module("fast_agent.hooks")
    assert set(hooks.__all__) <= set(dir(hooks))
    assert hooks.auto_compact_history.__name__ == "auto_compact_history"
    assert hooks.__dict__["auto_compact_history"] is hooks.auto_compact_history
    assert "fast_agent.hooks.compaction" in sys.modules
    assert all(getattr(hooks, name) is not None for name in hooks.__all__)
    with pytest.raises(AttributeError):
        hooks.missing_export


def test_runtime_request_import_defers_llm_request_params() -> None:
    runtime = importlib.import_module("fast_agent.cli.runtime")

    assert runtime.AgentRunRequest.__name__ == "AgentRunRequest"
    assert "fast_agent.llm.request_params" not in sys.modules


def test_agent_config_import_defers_mcp_client_session() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from fast_agent.agents.agent_types import AgentConfig; "
                "assert AgentConfig(name='test').name == 'test'; "
                "assert 'mcp.client.session' not in sys.modules"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
