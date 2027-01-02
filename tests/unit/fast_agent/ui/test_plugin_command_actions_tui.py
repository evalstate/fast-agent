from __future__ import annotations

import asyncio
import threading
import time
from typing import TYPE_CHECKING, Any, cast

import pytest

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.command_actions import (
    PluginCommandActionSpec,
)
from fast_agent.ui.prompt.completer import CompletionEngine
from fast_agent.utils.async_utils import run_in_thread

if TYPE_CHECKING:
    from fast_agent.core.agent_app import AgentApp


def test_plugin_commands_are_added_to_tui_completion() -> None:
    completer = CompletionEngine(
        agents=["dev"],
        current_agent="dev",
        agent_provider=cast(
            "AgentApp",
            _Provider(
                AgentConfig(
                    name="dev",
                    commands={
                        "review-last": PluginCommandActionSpec(
                            name="review-last",
                            description="Review the last assistant response",
                            input_hint="[agent]",
                            handler="commands.py:review_last",
                            key="c-x r",
                        )
                    },
                )
            ),
        ),
    )

    assert (
        completer.commands["review-last"]
        == "Review the last assistant response [agent] (key: c-x r)"
    )


def test_agent_plugin_command_overrides_global_completion() -> None:
    completer = CompletionEngine(
        agents=["dev"],
        current_agent="dev",
        agent_provider=cast(
            "AgentApp",
            _Provider(
                AgentConfig(
                    name="dev",
                    commands={
                        "draft": PluginCommandActionSpec(
                            name="draft",
                            description="Agent draft",
                            handler="agent.py:draft",
                        )
                    },
                ),
                plugin_commands={
                    "draft": PluginCommandActionSpec(
                        name="draft",
                        description="Global draft",
                        handler="global.py:draft",
                    )
                },
            ),
        ),
    )

    assert completer.commands["draft"] == "Agent draft"


def test_plugin_argument_completion_resolves_agent_relative_completer(tmp_path) -> None:
    command_file = tmp_path / "commands.py"
    command_file.write_text(
        "async def complete(ctx):\n    return ['alpha']\n",
        encoding="utf-8",
    )
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    completer = CompletionEngine(
        agents=["dev"],
        current_agent="dev",
        cwd=cwd,
        agent_provider=cast(
            "AgentApp",
            _Provider(
                AgentConfig(
                    name="dev",
                    source_path=tmp_path / "agent.md",
                    commands={
                        "review": PluginCommandActionSpec(
                            name="review",
                            description="Review",
                            handler="./commands.py:review",
                            completer="./commands.py:complete",
                        )
                    },
                )
            ),
        ),
    )

    completions = list(completer.complete("/review "))

    assert [completion.text for completion in completions] == ["alpha"]


def test_plugin_argument_completion_caches_loaded_module_across_keystrokes(tmp_path) -> None:
    counter_file = tmp_path / "loads.txt"
    command_file = tmp_path / "commands.py"
    command_file.write_text(
        f"from pathlib import Path\n"
        f"with Path({str(counter_file)!r}).open('a', encoding='utf-8') as fh:\n"
        f"    fh.write('1\\n')\n"
        f"async def complete(ctx):\n"
        f"    return ['alpha', 'beta']\n",
        encoding="utf-8",
    )
    completer = CompletionEngine(
        agents=["dev"],
        current_agent="dev",
        agent_provider=cast(
            "AgentApp",
            _Provider(
                AgentConfig(name="dev"),
                plugin_commands={
                    "review": PluginCommandActionSpec(
                        name="review",
                        description="Review",
                        handler="./commands.py:review",
                        completer="./commands.py:complete",
                    )
                },
                plugin_command_base_path=tmp_path,
            ),
        ),
    )

    first = list(completer.complete("/review "))
    second = list(completer.complete("/review al"))

    assert [c.text for c in first] == ["alpha", "beta"]
    assert [c.text for c in second] == ["alpha"]
    assert len(counter_file.read_text(encoding="utf-8").splitlines()) == 1


@pytest.mark.asyncio
async def test_plugin_argument_completion_runs_with_active_loop(tmp_path) -> None:
    command_file = tmp_path / "commands.py"
    command_file.write_text(
        "import asyncio\n"
        "async def complete(ctx):\n"
        "    await asyncio.sleep(0)\n"
        "    return ['alpha']\n",
        encoding="utf-8",
    )
    completer = CompletionEngine(
        agents=["dev"],
        current_agent="dev",
        agent_provider=cast(
            "AgentApp",
            _Provider(
                AgentConfig(name="dev"),
                plugin_commands={
                    "review": PluginCommandActionSpec(
                        name="review",
                        description="Review",
                        handler="./commands.py:review",
                        completer="./commands.py:complete",
                    )
                },
                plugin_command_base_path=tmp_path,
            ),
        ),
    )

    await asyncio.sleep(0)
    completions = list(completer.complete("/review "))

    assert [completion.text for completion in completions] == ["alpha"]


@pytest.mark.asyncio
async def test_plugin_argument_completion_timeout_does_not_wait_for_worker() -> None:
    release_worker = threading.Event()
    completer = CompletionEngine(agents=["dev"])
    completer._completion_wait_timeout_seconds = 0.01

    async def slow_completion():
        await run_in_thread(release_worker.wait)
        return ["late"]

    started_at = time.perf_counter()
    try:
        result = completer._run_plugin_command_completion(slow_completion)
        elapsed = time.perf_counter() - started_at

        assert result is None
        assert elapsed < 0.25
    finally:
        release_worker.set()
        await asyncio.sleep(0.05)


class _Agent:
    def __init__(self, config: AgentConfig) -> None:
        self.config = config


class _Provider:
    def __init__(
        self,
        config: AgentConfig,
        plugin_commands: dict[str, PluginCommandActionSpec] | None = None,
        plugin_command_base_path=None,
    ) -> None:
        self.agent = _Agent(config)
        self.plugin_commands = plugin_commands
        self.plugin_command_base_path = plugin_command_base_path

    def get_agent(self, name: str) -> Any:
        return self.agent


@pytest.mark.parametrize("source", ["native", "global", "agent"])
def test_session_completion_displays_active_browser_metadata(source: str) -> None:
    global_spec = PluginCommandActionSpec(
        "session",
        "Search archived sessions",
        "./browser.py:run",
        input_hint="[query]",
        key="c-x s",
    )
    agent_spec = PluginCommandActionSpec(
        "session",
        "Find project sessions",
        "./project.py:run",
        input_hint="[project]",
        key="c-x p",
    )
    provider = _Provider(
        AgentConfig(name="dev", commands={"session": agent_spec} if source == "agent" else None),
        {"session": global_spec} if source != "native" else None,
    )
    completer = CompletionEngine(
        agents=["dev"], current_agent="dev", agent_provider=cast("AgentApp", provider)
    )

    [completion] = completer.complete("/sess")
    assert completion.text == "session"
    meta = completion.display_meta_text
    if source == "native":
        assert "resume" in meta and "export" in meta
        return

    active = agent_spec if source == "agent" else global_spec
    assert active.description in meta
    assert active.input_hint and active.input_hint in meta
    assert active.key and active.key in meta
    assert "/session list" in meta
    if source == "agent":
        assert global_spec.description not in meta


def test_session_browser_extends_completion_without_replacing_native_actions(tmp_path) -> None:
    (tmp_path / "browser.py").write_text(
        "async def complete(ctx):\n"
        "    return ['--browse'] if ctx.completed_tokens else ['dirs', 'here', 'list']\n"
    )
    spec = PluginCommandActionSpec(
        "session", "Browse", "./browser.py:run", completer="./browser.py:complete"
    )
    provider = _Provider(AgentConfig(name="dev"), {"session": spec}, tmp_path)
    completer = CompletionEngine(
        agents=["dev"], current_agent="dev", agent_provider=cast("AgentApp", provider)
    )

    def names(text: str) -> list[str]:
        return [item.text for item in completer.complete(text)]

    assert names("/sess") == ["session"]
    assert names("/session ").count("list") == 1
    assert set(names("/session d")) == {"delete", "dirs"}
    assert names("/session dirs ") == ["--browse"]
    assert "latest" in names("/session export ")
    assert names("/session title ") == []
