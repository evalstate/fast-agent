"""Exercise the native handlers through FastMCP and a private fake hc, never a live core."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
from jsonschema import Draft202012Validator

from fast_agent import trace
from fast_agent.config import Settings
from fast_agent.integrations import herdr_client
from fast_agent.mcp.helpers.content_helpers import get_text
from fast_agent.tools.herdr_tool import build_herdr_tools

if TYPE_CHECKING:
    from fast_agent.agents.mcp_agent import McpAgent


_CHILD = {"name": "review", "address": "t2b", "parent": "t1", "state": "live"}
_AGENT = {**_CHILD, "status": {"app": "fast-agent", "state": "idle"}}
_IDLE = {"reason": "status", "status": "idle", "ended": True}
_SENT = {"turn": 1, "started": True}
_TEMPLATES = {
    "templates": [
        {"name": "reviewer", "command": "review --interactive", "description": "Review code"},
        {"name": "broken", "command": "bad", "error": "invalid template"},
        {"name": "missing-command"},
        {"name": "../unsafe", "command": "bad"},
    ]
}
_TEMPLATE_CHILD = {**_CHILD, "template": "reviewer"}
_MARKED_CHILD = {**_TEMPLATE_CHILD, "labels": {"fast-agent-worker-parent": "t1"}}
_FAKE = """
import json, os, sys, time
from pathlib import Path
assert os.environ["HC_SOCKET"] == "/my/hc.sock"
assert sys.argv[2] == "--json"
log = Path(__file__).with_name("calls")
calls = log.read_text().splitlines()
with log.open("a") as f:
    print(json.dumps([sys.argv[1], *sys.argv[3:]]), file=f)
reply = json.loads(os.environ["REPLIES"])[len(calls)]
if reply == "fail":
    sys.exit("command failed")
if reply == "stall":
    time.sleep(5)
if reply == "delay":
    while not log.with_name("release").exists():
        time.sleep(0.01)
    reply = json.loads(os.environ["CHILD"])
print(json.dumps(reply))
"""


class FakeCore:
    def __init__(self, root, monkeypatch):
        self.log = root / "calls"
        self.log.touch()
        fake = root / "hc"
        fake.write_text(f"#!{sys.executable}\n{_FAKE}")
        fake.chmod(0o755)
        self.agent = SimpleNamespace(
            herdr_role="coordinator",
            context=SimpleNamespace(config=Settings()),
            config=SimpleNamespace(model="p.current?reasoning=high"),
            _plugin_tool_session_cwd=lambda: root,
        )
        self.tools = {t.name: t for t in build_herdr_tools(cast("McpAgent", self.agent))}
        self.patch = monkeypatch
        monkeypatch.setenv("PATH", str(root))
        monkeypatch.setenv("HC_TERMINAL_ID", "t1")
        monkeypatch.setenv("HC_TERMINAL_SOCKET", "/my/hc.sock")
        monkeypatch.setenv("HC_SOCKET", "/wrong")

    def replies(self, *responses):
        self.log.write_text("")
        self.patch.setenv("REPLIES", json.dumps(responses))

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    async def run(self, tool, **kwargs):
        result = await self.tools[tool].run(kwargs)
        text = get_text(result.content[0])
        assert text is not None
        value = json.loads(text)
        meta = self.tools[tool].meta
        assert meta is not None
        schema = meta["fast_agent"]["ptc"]["returns"]
        Draft202012Validator(schema).validate(value)
        return value

    async def delegate(self, **kwargs):
        return await self.run("herdr_delegate", name="review", brief="Check", **kwargs)


@pytest.fixture
def hc(tmp_path, monkeypatch):
    if os.name == "nt":
        pytest.skip("fake hc uses a POSIX shebang")
    return FakeCore(tmp_path, monkeypatch)


def test_tool_schemas(hc):
    assert {key: list(t.parameters["properties"]) for key, t in hc.tools.items()} == {
        "herdr_delegate": ["name", "brief", "cwd", "model", "template"],
        "herdr_send": ["target", "message"],
        "herdr_list": ["templates"],
        "herdr_read": ["target", "lines", "max_chars"],
        "herdr_close": ["target"],
    }
    for tool in hc.tools.values():
        assert tool.meta["fast_agent"]["builtin"] == "herdr"
        assert tool.meta["fast_agent"]["inherit_to_clone"] is False


@pytest.mark.asyncio
async def test_interactive_startup_and_literal_brief_no_result_wait(hc, tmp_path, monkeypatch):
    hc.replies(
        _CHILD,
        {"reason": "message", "status": "idle"},
        {"reason": "timeout", "ended": False},
        _IDLE,
        _AGENT,
        _SENT,
    )
    script = tmp_path / "venv" / "fast-agent"
    script.parent.mkdir()
    script.touch()
    monkeypatch.setattr(sys, "argv", [str(script)])
    directory = tmp_path / "repo with spaces"
    directory.mkdir()
    home = str(tmp_path / "runtime home")
    hc.agent.context.config._fast_agent_home = home
    hc.agent.context.config._config_file = "project.yaml"
    brief = '--force\nCheck "$HOME" and $(echo quoted) `as-is`.'
    result = await hc.run("herdr_delegate", name="review", brief=brief, cwd=directory.name)
    assert result == {
        "status": "sent",
        "name": "review",
        "parent": "t1",
        "address": "t2b",
        "started": True,
    }
    run, *waits, get, send = hc.calls()
    assert run == [
        "run",
        "--bg",
        "--cwd",
        str(directory),
        "--name",
        "review",
        "--",
        str(script),
        "go",
        "--name",
        "review",
        "--shell",
        "--no-subagents",
        "--herdr-worker-parent",
        "t1",
        "--model",
        "p.current?reasoning=high",
        "--config-path",
        str(Path.cwd() / "project.yaml"),
        "--home",
        home,
    ]
    assert waits == [["wait", "t2b", "--timeout", "10"]] * 3
    assert get == ["get", "t2b"]
    assert send[:-1] == ["send", "--if", "idle", "--", "t2b"]
    assert send[-1].startswith(brief + "\n")
    assert 'herdr_send(target="t1"' in send[-1]
    assert "$HC_TERMINAL_ID" not in send[-1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("no_home", "session_history", "dual"),
    [(True, True, False), (False, False, False), (False, True, True)],
)
async def test_delegate_records_each_launch_without_changing_template_argv(
    hc, tmp_path, no_home, session_history, dual
):
    from fast_agent.trace.writer import journal_path
    from tests.unit.fast_agent.trace.test_actions import _request

    output = tmp_path / "private run.atif.jsonl"
    hc.agent.context.config._fast_agent_no_home = no_home
    hc.agent.context.config.session_history = session_history
    async with trace.capture_run(output, exclude_tool_errors=True):
        paths = []
        trace.model_returned(_request(native="herdr_delegate", template="herdr_delegate"))
        for call_id in ("native", "dynamic"):
            hc.replies(_CHILD, _IDLE, _AGENT, _SENT)
            with trace.action(call_id, "herdr_delegate"):
                await hc.delegate()
            run, _, _, send = hc.calls()
            path = Path(run[run.index("--atif2") + 1])
            assert path.parent == tmp_path / "private run.children"
            assert "--atif2-exclude-tool-errors" not in run
            assert ("--atif2-with-session" in run) is dual
            assert str(path) not in send[-1]
            paths.append(path)
        assert paths[0] != paths[1]
        hc.replies(_TEMPLATES, {**_TEMPLATE_CHILD, "first_message": {"sent": True}})
        with trace.action("template", "herdr_delegate"):
            await hc.delegate(template="reviewer")
        assert "--atif2" not in hc.calls()[1]

    for path in (journal_path(output), output):
        text = path.read_text()
        assert str(tmp_path) not in text
        assert "child_file" not in text and "hc.launch" not in text
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    [native, template] = [
        a for row in rows if row["type"] == "step" for a in row["step"]["actions"]
    ]
    dispatch, overlay = [row["extension"]["data"] for row in rows if row["type"] == "extension"]
    assert overlay["kind"] == "action.canonical"
    assert overlay["action_id"] == dispatch["action_id"] != native["action_id"]
    for action, path in zip([native, overlay], paths, strict=True):
        assert action["task_id"] == "t2b"
        assert action["canonical"]["type"] == "subagent"
        child = action["canonical"]["subagent"]
        assert child["agent_name"] == "review" and child["prompt"] == "Check"
        assert child["uri"] == f"private%20run.children/{path.name}"
    assert template["task_id"] == "t2b"
    assert "uri" not in template["canonical"]["subagent"]


@pytest.mark.asyncio
async def test_unbound_worker_launch_keeps_terminal_and_link(tmp_path):
    output = tmp_path / "coordinator.atif.jsonl"
    async with trace.capture_run(output):
        trace.worker_launched("t2b", "review", "Check", "coordinator.children/a.atif.jsonl")
    [launch] = [
        row["extension"]["data"]
        for line in output.read_text().splitlines()
        if (row := json.loads(line))["type"] == "extension"
    ]
    assert launch["kind"] == "hc.launch" and launch["terminal_id"] == "t2b"
    assert launch["uri"] == "coordinator.children/a.atif.jsonl"


@pytest.mark.asyncio
async def test_unsafe_child_directory_does_not_retry_or_fail_delegation(hc, tmp_path):
    (tmp_path / "run.children").symlink_to(tmp_path, target_is_directory=True)
    hc.replies(_CHILD, _IDLE, _AGENT, _SENT)
    with pytest.raises(trace.TraceError):
        async with trace.capture_run(tmp_path / "run.atif.jsonl"):
            result = await hc.delegate()
            assert result["status"] == "sent"
    assert [row[0] for row in hc.calls()] == ["run", "wait", "get", "send"]
    assert "--atif2" not in hc.calls()[0]


@pytest.mark.asyncio
async def test_model_override_and_no_home(hc, tmp_path):
    hc.replies(_CHILD, _IDLE, _AGENT, _SENT)
    hc.agent.context.config._fast_agent_no_home = True
    await hc.delegate(model="p.override")
    run = hc.calls()[0]
    assert run[run.index("--cwd") + 1] == str(tmp_path)
    assert run[run.index("--model") + 1] == "p.override"
    assert "--no-home" in run and "--home" not in run


@pytest.mark.asyncio
async def test_list_templates_exposes_only_usable_names_and_descriptions(hc):
    hc.replies({"terminals": [_CHILD]}, _TEMPLATES)
    assert await hc.run("herdr_list", templates=True) == {
        "self": "t1",
        "terminals": [_CHILD],
        "templates": [{"name": "reviewer", "description": "Review code"}],
    }
    assert hc.calls() == [["ls"], ["templates"]]


@pytest.mark.asyncio
async def test_template_and_model_are_mutually_exclusive(hc):
    with pytest.raises(ValueError):
        await hc.delegate(template="reviewer", model="p.override")
    assert not hc.calls()


@pytest.mark.asyncio
@pytest.mark.parametrize("template", ["--help", "../unsafe", ""])
async def test_unsafe_template_does_not_reach_hc(hc, template):
    with pytest.raises(ValueError):
        await hc.delegate(template=template)
    assert hc.calls() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("template", ["unknown", "broken"])
async def test_delegate_requires_an_installed_usable_template(hc, template):
    hc.replies(_TEMPLATES)
    with pytest.raises(ValueError):
        await hc.delegate(template=template)
    assert hc.calls() == [["templates"]]


@pytest.mark.asyncio
async def test_template_delegate_delivers_literal_brief_in_run(hc, tmp_path):
    directory = tmp_path / "review repo"
    directory.mkdir()
    brief = 'Check "$HOME"\nand $(echo quoted).'
    hc.replies(_TEMPLATES, {**_TEMPLATE_CHILD, "first_message": {"sent": True, "started": True}})
    result = await hc.run(
        "herdr_delegate", name="review", brief=brief, cwd=directory.name, template="reviewer"
    )
    assert result == {
        "status": "sent",
        "name": "review",
        "parent": "t1",
        "address": "t2b",
        "template": "reviewer",
        "started": True,
    }
    templates, run = hc.calls()
    assert templates == ["templates"]
    split = run.index("--")
    options = run[:split]
    assert options[0] == "run" and "--bg" in options
    assert options[options.index("--name") + 1] == "review"
    assert options[options.index("--cwd") + 1] == str(directory)
    assert options[options.index("--label") + 1] == "fast-agent-worker-parent=t1"
    template, message = run[split + 1 :]
    assert template == "reviewer"
    assert message.startswith(brief + "\n")
    assert "hc send t1 " in message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides", [{"address": "remote/t2b"}, {"parent": "t9"}, {"template": "other"}]
)
async def test_template_delegate_requires_matching_local_child(hc, overrides):
    receipt = {"sent": True, "started": True}
    hc.replies(_TEMPLATES, {**_TEMPLATE_CHILD, "first_message": receipt, **overrides})
    with pytest.raises(RuntimeError):
        await hc.delegate(template="reviewer")
    assert [call[0] for call in hc.calls()] == ["templates", "run"]


@pytest.mark.asyncio
@pytest.mark.parametrize("receipt", [{}, {"first_message": {}}, {"first_message": {"sent": False}}])
async def test_unconfirmed_template_delivery_reports_address_without_retry_or_cleanup(hc, receipt):
    hc.replies(_TEMPLATES, {**_TEMPLATE_CHILD, **receipt})
    with pytest.raises(RuntimeError, match="t2b"):
        await hc.delegate(template="reviewer")
    assert [call[0] for call in hc.calls()] == ["templates", "run"]


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["idle", "working"])
async def test_send_to_marked_template_child(hc, state):
    hc.replies({**_MARKED_CHILD, "status": {"app": "claude", "state": state}}, _SENT)
    result = await hc.run("herdr_send", target="review", message="update")
    assert result == {"status": "sent", "address": "t2b", "started": True}
    assert hc.calls() == [["get", "review"], ["send", "--if", state, "--", "t2b", "update"]]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides",
    [
        {"template": None},
        {"labels": None},
        {"labels": {}},
        {"labels": {"fast-agent-worker-parent": "t9"}},
        {"parent": "t9"},
        {"state": "finished"},
        {"status": {"app": "claude", "state": "blocked"}},
        {"status": {"app": "shell", "state": "idle"}},
    ],
)
async def test_template_send_requires_own_live_marked_child(hc, overrides):
    hc.replies({**_MARKED_CHILD, "status": {"app": "claude", "state": "idle"}, **overrides})
    with pytest.raises(ValueError):
        await hc.run("herdr_send", target="review", message="update")
    assert hc.calls() == [["get", "review"]]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "wait",
    [
        {"reason": "exit", "status": "idle"},
        {"reason": "status", "status": "blocked"},
        {"reason": "status", "status": "error"},
        "fail",
    ],
)
async def test_startup_failures_clean_up_without_sending(hc, wait):
    hc.replies(_CHILD, wait, _CHILD, {}, {})
    with pytest.raises(RuntimeError, match="closed review"):
        await hc.delegate()
    assert [a[0] for a in hc.calls()] == ["run", "wait", "get", "kill", "rm"]


@pytest.mark.asyncio
async def test_readiness_deadline(hc, monkeypatch):
    hc.replies(_CHILD, "stall", _CHILD, {}, {})
    monkeypatch.setattr(herdr_client, "_READY_SECONDS", 0.3)
    with pytest.raises(RuntimeError, match="did not become ready"):
        await asyncio.wait_for(hc.delegate(), 3)
    assert hc.calls()[-2:] == [["kill", "t2b"], ["rm", "t2b"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("launch", [True, False])
async def test_cancellation_collects_stable_id_and_closes_child(hc, tmp_path, monkeypatch, launch):
    monkeypatch.setenv("CHILD", json.dumps(_CHILD))
    hc.replies(*(["delay"] if launch else [_CHILD, "stall"]), _CHILD, {}, {})
    async with asyncio.timeout(4):
        task = asyncio.create_task(hc.delegate())
        while len(hc.log.read_text().splitlines()) < (1 if launch else 2):
            await asyncio.sleep(0.01)
        task.cancel()
        (tmp_path / "release").touch()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert hc.calls()[-3:] == [["get", "t2b"], ["kill", "t2b"], ["rm", "t2b"]]


@pytest.mark.asyncio
async def test_failed_send_does_not_retry_or_kill_a_nonchild(hc):
    hc.replies(_CHILD, _IDLE, _AGENT, "fail", {**_CHILD, "parent": "t9"})
    with pytest.raises(RuntimeError, match="hc send failed.*t2b.*cleanup failed"):
        await hc.delegate()
    assert [a[0] for a in hc.calls()] == ["run", "wait", "get", "send", "get"]


@pytest.mark.asyncio
async def test_unidentified_launch_does_not_clean_up_by_name(hc):
    hc.replies({"address": "remote/t2b"})
    with pytest.raises(RuntimeError, match="herdr_list for review"):
        await hc.delegate()
    assert len(hc.calls()) == 1


@pytest.mark.asyncio
async def test_neither_initial_nor_followup_send_can_target_a_shell(hc):
    hc.replies(_CHILD, _IDLE, _CHILD, _CHILD, {}, {})
    with pytest.raises(RuntimeError, match="live fast-agent"):
        await hc.delegate()
    assert "send" not in [call[0] for call in hc.calls()]
    hc.replies({**_CHILD, "status": {"app": "shell", "state": "idle"}})
    with pytest.raises(ValueError):
        await hc.run("herdr_send", target="review", message="hello")
    assert hc.calls() == [["get", "review"]]


@pytest.mark.asyncio
async def test_steer_by_name_and_report_only_to_verified_parent(hc):
    status = {"state": "working", "app": "fast-agent"}
    hc.replies({**_CHILD, "status": status}, _SENT)
    msg = "--wait\n$(true)"
    assert await hc.run("herdr_send", target="review", message=msg) == {
        "status": "sent",
        "address": "t2b",
        "started": True,
    }
    assert hc.calls() == [["get", "review"], ["send", "--if", "working", "--", "t2b", msg]]

    hc.agent.herdr_role = "worker"
    hc.agent.context.config._herdr_worker_parent = "t9"
    worker = {"address": "t1", "parent": "t9"}
    parent = {"state": "live", "address": "t9", "name": "lead", "status": status}
    hc.replies(worker, parent, _SENT)
    await hc.run("herdr_send", target="t9", message=msg)
    assert hc.calls() == [
        ["get", "t1"],
        ["get", "t9"],
        ["send", "--if", "working", "--", "t9", msg],
    ]
    for current, target in [(worker, "t2b"), ({**worker, "parent": "t3"}, "t9")]:
        hc.replies(current, parent)
        with pytest.raises(ValueError, match="parent"):
            await hc.run("herdr_send", target=target, message=msg)
        assert all(call[0] == "get" for call in hc.calls())


@pytest.mark.asyncio
async def test_child_scope_and_bounded_read(hc):
    foreign = {**_AGENT, "parent": "t9"}
    hc.replies(
        {"terminals": [_CHILD, foreign, {**_CHILD, "address": "remote/t3"}]},
        _CHILD,
        {"text": "long screen", "complete": True},
    )
    assert await hc.run("herdr_list") == {"self": "t1", "terminals": [_CHILD]}
    read = await hc.run("herdr_read", target="review", lines=5, max_chars=6)
    assert read == {"address": "t2b", "text": "screen", "truncated": True, "why": None}
    assert hc.calls()[-1] == ["read", "t2b", "--lines", "5"]
    for tool in ("herdr_send", "herdr_read", "herdr_close"):
        hc.replies(foreign)
        with pytest.raises(ValueError, match="direct child"):
            await hc.run(
                tool, target="review", **({"message": "check"} if tool == "herdr_send" else {})
            )
        assert hc.calls() == [["get", "review"]]


@pytest.mark.asyncio
async def test_close_uses_stable_address(hc):
    hc.replies(_CHILD, {}, {})
    assert await hc.run("herdr_close", target="review") == {"status": "closed", "address": "t2b"}
    assert hc.calls() == [["get", "review"], ["kill", "t2b"], ["rm", "t2b"]]
    hc.replies({**_CHILD, "state": "finished"}, {})
    await hc.run("herdr_close", target="t2b")
    assert hc.calls() == [["get", "t2b"], ["rm", "t2b"]]


@pytest.mark.asyncio
async def test_cached_tools_cannot_bypass_role_or_missing_environment(hc, monkeypatch):
    for role in ("off", "worker"):
        hc.agent.herdr_role = role
        for tool, args in [
            ("herdr_list", {}),
            ("herdr_delegate", {"name": "review", "brief": "check"}),
            ("herdr_send", {"target": "t2b", "message": "check"}),
            ("herdr_read", {"target": "t2b"}),
            ("herdr_close", {"target": "t2b"}),
        ]:
            with pytest.raises(RuntimeError, match="Herdr"):
                await hc.run(tool, **args)
    hc.agent.herdr_role = "coordinator"
    for key in ("HC_TERMINAL_ID", "HC_TERMINAL_SOCKET", "PATH"):
        with monkeypatch.context() as patch, pytest.raises(RuntimeError, match="active local"):
            patch.setenv(key, "")
            await hc.run("herdr_list")
    assert not hc.calls()


@pytest.mark.asyncio
async def test_invalid_inputs_rejected_before_launch(hc):
    for name, brief, model in (("--on", "b", None), ("a", " ", None), ("a", "b", "-p")):
        with pytest.raises(ValueError):
            await hc.run("herdr_delegate", name=name, brief=brief, model=model)
    with pytest.raises(ValueError):
        await hc.run("herdr_read", target="t3", max_chars=0)
    with pytest.raises(ValueError):
        await hc.run("herdr_read", target="t3", lines=201)
    with pytest.raises(ValueError):
        await hc.run("herdr_close", target="somewhere/t3")
    for message in ("a\x1b[0m", "é" * 32_001):
        with pytest.raises(ValueError):
            await hc.run("herdr_send", target="review", message=message)
    assert not hc.calls()
