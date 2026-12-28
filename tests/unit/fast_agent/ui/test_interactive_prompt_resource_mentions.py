from __future__ import annotations

import base64
from typing import TYPE_CHECKING, Any, cast

import pytest
from mcp_types import EmbeddedResource, ReadResourceResult, TextResourceContents

from fast_agent.types import PromptMessageExtended
from fast_agent.ui import interactive_prompt
from fast_agent.ui.interactive_prompt import InteractivePrompt
from fast_agent.ui.prompt import input as prompt_input
from tests.unit.fast_agent.ui._interactive_prompt_stubs import (
    StubAgent,
    StubAgentApp,
    patch_prompt_inputs,
    run_prompt_loop,
)

if TYPE_CHECKING:
    from pathlib import Path


class _MentionAgent(StubAgent):
    async def get_resource(self, resource_uri: str, namespace: str | None = None):
        assert namespace == "demo"
        return ReadResourceResult(
            contents=[
                TextResourceContents(
                    uri=resource_uri,
                    mime_type="text/plain",
                    text="payload",
                )
            ]
        )


class _LocalMentionAgent(_MentionAgent):
    async def get_resource(self, resource_uri: str, namespace: str | None = None):
        del resource_uri, namespace
        raise AssertionError("local file mentions should not call agent resource lookup")


class _UnavailableMentionAgentApp(StubAgentApp):
    def _agent(self, agent_name: str | None = None) -> _MentionAgent:
        raise RuntimeError("missing")


def _mention_app(*, local_only: bool = False) -> StubAgentApp:
    agent: StubAgent = (
        _LocalMentionAgent(name="agent1") if local_only else _MentionAgent(name="agent1")
    )
    return StubAgentApp({"agent1": agent})


@pytest.mark.asyncio
async def test_prompt_loop_materializes_resource_mentions(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_prompt_inputs(monkeypatch, ["Summarize ^demo:file:///tmp/report.md", "STOP"])
    sent_payloads: list[str | PromptMessageExtended] = []

    async def fake_send(payload: str | PromptMessageExtended, _agent_name: str) -> str:
        sent_payloads.append(payload)
        return "ok"

    await run_prompt_loop(_mention_app(), default_agent="agent1", send_func=fake_send)

    assert len(sent_payloads) == 1
    payload = sent_payloads[0]
    assert isinstance(payload, PromptMessageExtended)
    assert any(isinstance(item, EmbeddedResource) for item in payload.content)
    assert payload.first_text() == "Summarize"


@pytest.mark.asyncio
async def test_prompt_loop_materializes_local_file_mentions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "pixel.png"
    image_path.write_bytes(
        base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
            "+A8AAQUBAScY42YAAAAASUVORK5CYII="
        )
    )
    patch_prompt_inputs(monkeypatch, [f"Compare ^file:{image_path}", "STOP"])
    sent_payloads: list[str | PromptMessageExtended] = []

    async def fake_send(payload: str | PromptMessageExtended, _agent_name: str) -> str:
        sent_payloads.append(payload)
        return "ok"

    await run_prompt_loop(
        _mention_app(local_only=True),
        default_agent="agent1",
        send_func=fake_send,
    )

    assert len(sent_payloads) == 1
    payload = sent_payloads[0]
    assert isinstance(payload, PromptMessageExtended)
    assert payload.first_text() == "Compare"
    assert any(getattr(item, "type", None) == "image" for item in payload.content)


@pytest.mark.asyncio
async def test_prompt_loop_resolves_attach_paths_from_shell_working_dir(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    shell_dir = tmp_path / "shell-cwd"
    shell_dir.mkdir()
    notes = shell_dir / "notes.txt"
    notes.write_text("hello", encoding="utf-8")

    def _use_prefill(kwargs: dict[str, Any]) -> str:
        prefill = kwargs.get("pre_populate_buffer", "")
        assert str(notes.resolve()) in prefill
        return prefill

    patch_prompt_inputs(monkeypatch, ["/attach ./notes.txt", _use_prefill, "STOP"])
    monkeypatch.setattr(prompt_input, "resolve_shell_working_dir", lambda **_kwargs: shell_dir)
    sent_payloads: list[str | PromptMessageExtended] = []

    async def fake_send(payload: str | PromptMessageExtended, _agent_name: str) -> str:
        sent_payloads.append(payload)
        return "ok"

    await run_prompt_loop(
        _mention_app(local_only=True),
        default_agent="agent1",
        send_func=fake_send,
    )

    assert len(sent_payloads) == 1
    payload = sent_payloads[0]
    assert isinstance(payload, PromptMessageExtended)
    assert any(isinstance(item, EmbeddedResource) for item in payload.content)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "app_kind",
        "agent_name",
        "user_input_template",
        "expected_payload",
        "expected_prefix",
        "expected_substrings",
    ),
    [
        pytest.param(
            "local",
            "agent1",
            "can you see ^file:{missing}",
            None,
            "Failed to resolve resource mentions: ",
            ("^file:{missing}", "{missing}"),
            id="missing-local-file",
        ),
        pytest.param(
            "unavailable",
            "[draft]",
            "Read ^demo:file:///tmp/report.md",
            None,
            "Unable to resolve resource mentions: agent '[draft]' unavailable",
            (),
            id="unavailable-agent-literal",
        ),
        pytest.param(
            "remote",
            "agent1",
            "Read ^demo:file:///repo/{branch}[draft]",
            "Read ^demo:file:///repo/{branch}[draft]",
            "Malformed resource mention '^demo:file:///repo/{branch}[draft]'",
            (),
            id="malformed-mention-warning",
        ),
    ],
)
async def test_resolve_prompt_payload_error_and_warning_reporting(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    app_kind: str,
    agent_name: str,
    user_input_template: str,
    expected_payload: str | None,
    expected_prefix: str,
    expected_substrings: tuple[str, ...],
) -> None:
    missing = tmp_path / "missing.png"
    user_input = user_input_template.replace("{missing}", str(missing))
    printed: list[object] = []
    monkeypatch.setattr(interactive_prompt, "rich_print", printed.append)

    if app_kind == "unavailable":
        app: StubAgentApp = _UnavailableMentionAgentApp({"agent1": _MentionAgent(name="agent1")})
    else:
        app = _mention_app(local_only=(app_kind == "local"))

    payload = await InteractivePrompt()._resolve_prompt_payload(
        prompt_provider=cast("Any", app),
        agent_name=agent_name,
        user_input=user_input,
    )

    assert payload == expected_payload
    assert len(printed) == 1
    message = str(getattr(printed[0], "plain", printed[0]))
    if app_kind == "unavailable":
        assert message == expected_prefix
    else:
        assert message.startswith(expected_prefix)
    for snippet in expected_substrings:
        assert snippet.replace("{missing}", str(missing)) in message


@pytest.mark.asyncio
async def test_resolve_prompt_payload_uses_shell_working_dir_for_local_file_mentions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    shell_dir = tmp_path / "shell-cwd"
    shell_dir.mkdir()
    notes = shell_dir / "notes.txt"
    notes.write_text("hello", encoding="utf-8")

    monkeypatch.setattr(prompt_input, "resolve_shell_working_dir", lambda **_kwargs: shell_dir)

    payload = await InteractivePrompt()._resolve_prompt_payload(
        prompt_provider=cast("Any", _mention_app(local_only=True)),
        agent_name="agent1",
        user_input="Read ^file:./notes.txt",
    )

    assert isinstance(payload, PromptMessageExtended)
    assert payload.first_text() == "Read"
    assert any(isinstance(item, EmbeddedResource) for item in payload.content)
