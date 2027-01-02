"""Exercise the v9 lease with built-in passthrough and a real provider over mock HTTP."""

from __future__ import annotations

import asyncio
import json
import os
import socket
from contextlib import AsyncExitStack
from pathlib import Path

import httpx2
import pytest
from rich.text import Text

from fast_agent import config, trace
from fast_agent.core.exceptions import ModelConfigError
from fast_agent.llm.fastagent_llm import FastAgentLLM
from fast_agent.llm.pricing import price_turn_usage
from fast_agent.llm.provider_types import Provider
from fast_agent.ptc import PTC_TOOL_NAME
from fast_agent.session.journal.agent import dedicated_agent
from fast_agent.session.journal.runtime import LocalSession

pytest.importorskip("pydantic_monty")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="local journal requires POSIX storage"),
]


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def deny(*args: object, **kwargs: object) -> None:
        pytest.fail("unexpected network access")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def _sandbox(code: str) -> str:
    return f"***CALL_TOOL {PTC_TOOL_NAME} {json.dumps({'code': code})}"


async def test_passthrough_sandbox_reopens_without_v8_or_extensions(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = workspace / ".fast-agent"
    (workspace / "fast-agent.yaml").write_text(
        """session_history: true
default_model: openai.gpt-5.6-sol
plugins: {enabled: [unexpected]}
mcp: {servers: {unexpected: {command: never-run}}}
discovery: {tools_enabled: true}
skills: {directories: [skills]}
logger: {show_chat: true, show_tools: true}
"""
    )
    (workspace / "AGENTS.md").write_text("Not part of this conversation")
    async with (
        dedicated_agent("coder", model="passthrough", workspace=workspace) as agent,
        LocalSession.create(home, agent, workspace=workspace) as live,
    ):
        sid = live.session_id
        assert agent.initialized
        assert "Not part of this conversation" not in agent.instruction
        assert [tool.name for tool in (await agent.list_tools()).tools] == [PTC_TOOL_NAME]
        assert (await live.send("hello")).first_text() == "hello"
        await live.send(_sandbox('await store("value", 42)'))
        history = list(agent.message_history)
    assert not agent.initialized

    async with (
        dedicated_agent("coder", model="passthrough", workspace=workspace) as fresh,
        LocalSession.open(home, sid, fresh, workspace=workspace) as resumed,
    ):
        assert fresh.llm is not agent.llm
        assert fresh.message_history == history
        result = await resumed.send(_sandbox('await load("value")'))
        assert result.first_text().endswith("\n42")
        assert (await resumed.send("more")).first_text() == "more"
        assert fresh.usage_accumulator is not None and not fresh.usage_accumulator.turns
    assert not (home / "sessions").exists()
    assert capsys.readouterr().out == ""


async def test_overlapping_leases_can_change_tasks_without_changing_process_state(
    workspace: Path,
) -> None:
    first, second = workspace / "first", workspace / "second"
    for path in (first, second):
        path.mkdir()
        (path / "fast-agent.yaml").write_text(
            f"model_references:\n  project:\n    {path.name}: passthrough\n"
        )
    async with AsyncExitStack() as stack:
        left = await stack.enter_async_context(
            dedicated_agent("coder", model="$project.first", workspace=first)
        )
        right = await stack.enter_async_context(
            dedicated_agent("coder", model="$project.second", workspace=second)
        )
        assert left.context is not right.context
        assert left.ptc_store is not right.ptc_store
        assert left.usage_accumulator is not right.usage_accumulator
        assert (left.config.cwd, right.config.cwd) == (first, second)
        a = await stack.enter_async_context(
            LocalSession.create(first / ".fast-agent", left, workspace=first)
        )
        b = await stack.enter_async_context(
            LocalSession.create(second / ".fast-agent", right, workspace=second)
        )
        await asyncio.gather(a.send(_sandbox('await store("value", 1)')), b.send("other"))
        assert [m.first_text() for m in right.message_history] == ["other", "other"]
        assert right.ptc_store is not None and not right.ptc_store.has_state
        assert Path.cwd() == workspace
        assert config._settings is None
        await asyncio.create_task(stack.aclose())
    assert not left.initialized and not right.initialized


async def test_real_provider_preserves_usage_and_explicit_trace(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    home = workspace / ".fast-agent"
    home.mkdir(mode=0o700)
    (home / "fast-agent.yaml").write_text(
        """model_references:
  team: {writer: "openai.gpt-5.6-sol?context_window=64000"}
openai: {base_url: "https://offline.invalid/v1"}
llm_retries: 0
"""
    )
    (home / "fast-agent.secrets.yaml").write_text("openai: {api_key: offline-test}")
    sent: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        chunk = {
            "id": "reply",
            "created": 1,
            "model": json.loads(request.content)["model"],
            "object": "chat.completion.chunk",
        }
        delta = {"role": "assistant", "content": "answer"}
        choice = {"index": 0, "finish_reason": "stop", "delta": delta}
        usage = {"prompt_tokens": 11, "completion_tokens": 2, "total_tokens": 13}
        chunks = [{**chunk, "choices": [choice]}, {**chunk, "choices": [], "usage": usage}]
        data = "".join(f"data: {json.dumps(row)}\n\n" for row in chunks)
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, text=data + "data: [DONE]\n\n"
        )

    monkeypatch.setattr(
        "openai.DefaultAioHttpClient",
        lambda **kwargs: httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
    )
    output = workspace / "explicit.atif.jsonl"
    async with (
        trace.capture_run(output),
        dedicated_agent("coder", model="$team.writer", workspace=workspace) as agent,
        LocalSession.create(home, agent, workspace=workspace) as live,
    ):
        sid = live.session_id
        assert not sent
        assert isinstance(agent.llm, FastAgentLLM)
        assert agent.llm.provider is Provider.OPENAI
        agent.llm.display.show_status_message(Text("provider status"))
        assert (await live.send("question")).first_text() == "answer"
        assert agent.usage_accumulator is not None
        (turn,) = agent.usage_accumulator.turns
        assert (turn.prompt.total, turn.completion.total) == (11, 2)
        price = price_turn_usage(turn).cost_usd
        assert price is not None and price > 0

    async with (
        dedicated_agent("coder", model="$team.writer", workspace=workspace) as fresh,
        LocalSession.open(home, sid, fresh, workspace=workspace),
    ):
        assert fresh.usage_accumulator is not None
        assert fresh.usage_accumulator.current_context_tokens == 13
        (restored,) = fresh.usage_accumulator.turns
        assert price_turn_usage(restored).cost_usd == price
    async with (
        dedicated_agent("coder", model="passthrough", workspace=workspace) as offline,
        LocalSession.open(home, sid, offline, workspace=workspace),
    ):
        assert offline.usage_accumulator is not None
        assert offline.usage_accumulator.model == "passthrough"
        (prior,) = offline.usage_accumulator.turns
        assert prior.model == turn.model
        assert price_turn_usage(prior).cost_usd == price
    (request,) = sent
    assert str(request.url) == "https://offline.invalid/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer offline-test"
    body = json.loads(request.content)
    assert body["model"] == "gpt-5.6-sol"
    assert [tool["function"]["name"] for tool in body["tools"]] == [PTC_TOOL_NAME]
    assert "answer" in output.read_text()
    assert capsys.readouterr().out == ""


async def test_hosted_tools_and_implicit_provider_fallback_are_disabled(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAST_AGENT_MODEL", "passthrough")
    with pytest.raises(ModelConfigError):
        async with dedicated_agent("coder", model="$unknown.model", workspace=workspace):
            pytest.fail("an unresolved model must not use the ambient default")

    model = "responses.gpt-5.6-sol?web_search=on"
    async with dedicated_agent("coder", model=model, workspace=workspace) as agent:
        assert agent.llm is not None and not agent.llm.web_search_enabled
        assert [tool.name for tool in (await agent.list_tools()).tools] == [PTC_TOOL_NAME]


async def test_process_overlays_cannot_redirect_another_workspace_or_passthrough(
    workspace: Path,
) -> None:
    overlays = workspace / ".fast-agent" / "model-overlays"
    overlays.mkdir(parents=True)
    for name in ("alias", "passthrough"):
        (overlays / f"{name}.yaml").write_text(f"name: {name}\nprovider: openai\nmodel: custom")
    other = workspace / "other"
    other.mkdir()

    async with dedicated_agent("coder", model="alias", workspace=workspace) as agent:
        assert agent.llm is not None and agent.llm.model_name == "custom"
    with pytest.raises(ModelConfigError, match="outside"):
        async with dedicated_agent("coder", model="alias", workspace=other):
            pytest.fail("unexpected cross-workspace model")
    with pytest.raises(ModelConfigError, match="offline"):
        async with dedicated_agent("coder", model="passthrough", workspace=workspace):
            pytest.fail("unexpected remote model")
