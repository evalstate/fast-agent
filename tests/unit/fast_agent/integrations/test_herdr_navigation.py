"""Herdr navigation contract. Never contact a running window."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest

from fast_agent.integrations import herdr_navigation as nav
from fast_agent.integrations.hc_children import HcEnvironment
from fast_agent.integrations.herdr_terminals import HerdrTerminal

pytestmark = pytest.mark.asyncio

_APP = "/custom path/herdr-app"
_WINDOW = {
    "spaces": [
        {
            "id": "sp1",
            "tabs": [
                {
                    "id": "tb1",
                    "terminals": [{"terminal": "t1", "pane": "p1", "sub_agents": ["t2", "lab/t3"]}],
                }
            ],
        },
        {
            "id": "lab/sp2",
            "tabs": [
                {"id": "lab/tb0", "terminals": []},
                {
                    "id": "lab/tb2",
                    "terminals": [{"terminal": "lab/t3", "pane": "p2", "sub_agents": ["lab/t4"]}],
                },
            ],
        },
    ]
}
_TERMINALS = (
    HerdrTerminal(address="t1", space_id="sp1", tab_id="tb1"),
    HerdrTerminal(address="t2", parent="t1"),
    HerdrTerminal(address="t5", parent="t2"),
    HerdrTerminal(address="lab/t3", space_id="sp2", tab_id="tb2"),
    HerdrTerminal(address="lab/t4", parent="lab/t3"),
    HerdrTerminal(address="t3"),
    HerdrTerminal(address="other/t9"),
)


def _process(reply: object, code: int = 0) -> Mock:
    stdout = asyncio.StreamReader()
    stdout.feed_data(reply if isinstance(reply, bytes) else json.dumps(reply).encode())
    stdout.feed_eof()
    return Mock(stdout=stdout, returncode=code, wait=AsyncMock(return_value=code))


@pytest.fixture
def spawn(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    monkeypatch.setenv("HC_TERMINAL_ID", "t1")
    monkeypatch.setenv("FAST_AGENT_HERDR_APP", _APP)
    monkeypatch.delenv("FAST_AGENT_HERDR_APP_MACHINE", raising=False)
    execute = AsyncMock()
    monkeypatch.setattr(asyncio, "create_subprocess_exec", execute)
    return execute


@pytest.fixture
def snapshot(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    listing = AsyncMock(return_value=_TERMINALS)
    monkeypatch.setattr(nav, "list_herdr_terminals", listing)
    return listing


@pytest.mark.parametrize(
    ("source", "target", "peek", "action"),
    [
        ("t1", "lab/t3", False, "pane.focus"),
        ("t2", "lab/t3", True, "terminal.peek"),
        ("t5", "t2", True, "terminal.peek"),  # nested grandchild not in sub_agents
        ("lab/t4", "t1", False, "pane.focus"),
        ("t1", "lab/t4", False, "terminal.peek"),
        ("t1", "t3", False, "terminal.peek"),  # not lab/t3
    ],
)
async def test_navigation(
    monkeypatch: pytest.MonkeyPatch,
    spawn: AsyncMock,
    snapshot: AsyncMock,
    source: str,
    target: str,
    peek: bool,
    action: str,
) -> None:
    monkeypatch.setenv("HC_TERMINAL_ID", source)
    spawn.side_effect = [_process(_WINDOW), _process({"ok": True})]
    assert await nav.navigate_herdr_terminal(target, peek=peek) is None
    snapshot.assert_awaited_once_with(include_self=True)
    assert [call.args for call in spawn.await_args_list] == [
        (_APP, "ls"),
        (_APP, "do", action, "--terminal", target),
    ]


@pytest.mark.parametrize("source", ["", "t3", "t4", "other/t1"])
async def test_requires_exact_source_even_for_peek(
    monkeypatch: pytest.MonkeyPatch, spawn: AsyncMock, snapshot: AsyncMock, source: str
) -> None:
    monkeypatch.setenv("HC_TERMINAL_ID", source)
    spawn.return_value = _process(_WINDOW)
    assert await nav.navigate_herdr_terminal("t1", peek=True)
    assert [call.args for call in spawn.await_args_list] == ([(_APP, "ls")] if source else [])
    if not source:
        snapshot.assert_not_awaited()


@pytest.mark.parametrize(
    "reply",
    [
        b"not JSON",
        [],
        {"spaces": None},
        {"error": "private"},
        {"spaces": [{"id": "sp1", "tabs": [{"id": "tb1", "terminals": [{"terminal": ""}]}]}]},
        {
            "spaces": [
                {
                    "id": "sp1",
                    "tabs": [{"id": "tb1", "terminals": [{"terminal": "t1", "pane": "p1"}]}],
                },
                {
                    "id": "sp2",
                    "tabs": [{"id": "tb2", "terminals": [{"terminal": "t1", "pane": "p2"}]}],
                },
            ]
        },
    ],
)
async def test_unusable_listing_never_navigates(
    spawn: AsyncMock, snapshot: AsyncMock, reply: object
) -> None:
    spawn.return_value = _process(reply)
    error = await nav.navigate_herdr_terminal("t1", peek=False)
    assert error and "private" not in error
    spawn.assert_awaited_once()
    snapshot.assert_not_awaited()


@pytest.mark.parametrize(
    ("terminals", "window"),
    [
        # Wrong core collision: reused t1 with different space_id or tab_id
        ((HerdrTerminal(address="t1", space_id="wrong", tab_id="tb1"),), _WINDOW),
        ((HerdrTerminal(address="t1", space_id="sp1", tab_id="wrong"),), _WINDOW),
        # Missing anchor labels
        ((HerdrTerminal(address="t1", space_id="", tab_id="tb1"),), _WINDOW),
        # Missing window space/tab ids
        (
            (HerdrTerminal(address="t1", space_id="sp1", tab_id="tb1"),),
            {
                "spaces": [
                    {"tabs": [{"id": "tb1", "terminals": [{"terminal": "t1", "pane": "p1"}]}]}
                ]
            },
        ),
        (
            (HerdrTerminal(address="t1", space_id="sp1", tab_id="tb1"),),
            {
                "spaces": [
                    {"id": "sp1", "tabs": [{"terminals": [{"terminal": "t1", "pane": "p1"}]}]}
                ]
            },
        ),
        # Snapshot unavailable
        (None, _WINDOW),
    ],
)
async def test_missing_or_mismatched_anchor_identity_never_navigates(
    spawn: AsyncMock,
    snapshot: AsyncMock,
    terminals: tuple[HerdrTerminal, ...] | None,
    window: dict[str, object],
) -> None:
    snapshot.return_value = terminals
    spawn.return_value = _process(window)
    assert await nav.navigate_herdr_terminal("t1", peek=True)
    assert [call.args for call in spawn.await_args_list] == [(_APP, "ls")]


@pytest.mark.parametrize(
    "terminals",
    [
        # Missing intermediate parent link
        (
            HerdrTerminal(address="t1", space_id="sp1", tab_id="tb1"),
            HerdrTerminal(address="t5", parent="t2"),
        ),
        # Cycle before reaching pane owner
        (
            HerdrTerminal(address="t1", space_id="sp1", tab_id="tb1"),
            HerdrTerminal(address="t2", parent="t5"),
            HerdrTerminal(address="t5", parent="t2"),
        ),
        # Anchor label mismatch for nested child
        (
            HerdrTerminal(address="t1", space_id="other", tab_id="tb1"),
            HerdrTerminal(address="t2", parent="t1"),
            HerdrTerminal(address="t5", parent="t2"),
        ),
    ],
)
async def test_nested_peek_failures_never_navigate(
    monkeypatch: pytest.MonkeyPatch,
    spawn: AsyncMock,
    snapshot: AsyncMock,
    terminals: tuple[HerdrTerminal, ...],
) -> None:
    monkeypatch.setenv("HC_TERMINAL_ID", "t5")
    snapshot.return_value = terminals
    spawn.return_value = _process(_WINDOW)
    assert await nav.navigate_herdr_terminal("t1", peek=True)
    assert [call.args for call in spawn.await_args_list] == [(_APP, "ls")]


async def test_target_must_be_live_in_snapshot(spawn: AsyncMock, snapshot: AsyncMock) -> None:
    snapshot.return_value = (HerdrTerminal(address="t1", space_id="sp1", tab_id="tb1"),)
    spawn.return_value = _process(_WINDOW)
    assert await nav.navigate_herdr_terminal("lab/t3", peek=True)
    assert [call.args for call in spawn.await_args_list] == [(_APP, "ls")]


@pytest.mark.parametrize(
    ("target_space", "target_tab", "allowed"),
    [
        ("sp2", "tb2", True),
        ("", "", False),
        ("sp2", "", True),  # app adopted a space-only terminal
        ("wrong", "tb2", False),
        ("sp2", "wrong", False),
    ],
)
async def test_remote_target_label_mismatch_rejected(
    spawn: AsyncMock,
    snapshot: AsyncMock,
    target_space: str,
    target_tab: str,
    allowed: bool,
) -> None:
    snapshot.return_value = (
        HerdrTerminal(address="t1", space_id="sp1", tab_id="tb1"),
        HerdrTerminal(address="lab/t3", space_id=target_space, tab_id=target_tab),
    )
    spawn.side_effect = (
        [_process(_WINDOW), _process({"ok": True})] if allowed else [_process(_WINDOW)]
    )
    result = await nav.navigate_herdr_terminal("lab/t3", peek=False)
    if allowed:
        assert result is None
        assert [call.args for call in spawn.await_args_list] == [
            (_APP, "ls"),
            (_APP, "do", "pane.focus", "--terminal", "lab/t3"),
        ]
    else:
        assert result
        assert [call.args for call in spawn.await_args_list] == [(_APP, "ls")]


@pytest.mark.parametrize(
    ("reply", "code"),
    [({"error": "\x1b[31mprivate\n"}, 0), ({"ok": True}, 1), (b"private", 0), ({"ok": False}, 0)],
)
async def test_command_failure_is_safe_and_not_retried(
    spawn: AsyncMock, snapshot: AsyncMock, reply: object, code: int
) -> None:
    spawn.side_effect = [_process(_WINDOW), _process(reply, code)]
    error = await nav.navigate_herdr_terminal("lab/t3", peek=False)
    assert error and error.isprintable() and "private" not in error
    assert spawn.await_count == 2


async def test_missing_executable(spawn: AsyncMock, snapshot: AsyncMock) -> None:
    spawn.side_effect = FileNotFoundError("private")
    error = await nav.navigate_herdr_terminal("t2", peek=True)
    assert error and "private" not in error


async def test_oversized_listing_never_navigates(
    monkeypatch: pytest.MonkeyPatch, spawn: AsyncMock, snapshot: AsyncMock
) -> None:
    monkeypatch.setattr(nav, "_MAX_OUTPUT", 64)
    spawn.return_value = _process(_WINDOW)
    assert await nav.navigate_herdr_terminal("t2", peek=False)
    spawn.assert_awaited_once()


async def test_timeout_stops_client(
    monkeypatch: pytest.MonkeyPatch, spawn: AsyncMock, snapshot: AsyncMock
) -> None:
    monkeypatch.setattr(nav, "_TIMEOUT_SECONDS", 0.05)
    proc = Mock(stdout=asyncio.StreamReader(), returncode=None, communicate=AsyncMock())
    spawn.return_value = proc
    assert await nav.navigate_herdr_terminal("t2", peek=False)
    proc.kill.assert_called_once()
    proc.communicate.assert_awaited_once()
    spawn.assert_awaited_once()


async def test_windows_path_fallback(
    monkeypatch: pytest.MonkeyPatch, spawn: AsyncMock, snapshot: AsyncMock
) -> None:
    monkeypatch.delenv("FAST_AGENT_HERDR_APP")
    which = Mock(side_effect=[None, "/path/herdr-app.exe"])
    monkeypatch.setattr(nav.shutil, "which", which)
    spawn.return_value = _process({"spaces": []})
    assert await nav.navigate_herdr_terminal("t2", peek=False)
    assert [call.args for call in which.call_args_list] == [("herdr-app",), ("herdr-app.exe",)]
    assert [call.args for call in spawn.await_args_list] == [("/path/herdr-app.exe", "ls")]


async def test_wsl_current_user_only(
    monkeypatch: pytest.MonkeyPatch, spawn: AsyncMock, snapshot: AsyncMock
) -> None:
    monkeypatch.delenv("FAST_AGENT_HERDR_APP")
    monkeypatch.setattr(nav.Path, "exists", lambda self: True)
    app = "/mnt/c/Users/Current User/AppData/Local/Programs/herdr-app/herdr-app.exe"
    monkeypatch.setattr(nav.shutil, "which", lambda name: app if name == app else None)
    spawn.side_effect = [
        _process(rb"    Local AppData    REG_SZ    C:\Users\Current User\AppData\Local"),
        _process(app.encode() + b"\n"),
        _process(_WINDOW),
        _process({"ok": True}),
    ]
    assert await nav.navigate_herdr_terminal("lab/t3", peek=False) is None
    reg, convert, listing, action = spawn.await_args_list
    assert reg.args[2].startswith("HKCU\\")
    assert convert.args == (
        "/usr/bin/wslpath",
        "-u",
        r"C:\Users\Current User\AppData\Local\Programs\herdr-app\herdr-app.exe",
    )
    assert listing.args == (app, "ls")
    assert action.args == (app, "do", "pane.focus", "--terminal", "lab/t3")


@pytest.fixture
def remote_viewer(monkeypatch: pytest.MonkeyPatch, spawn: AsyncMock) -> AsyncMock:
    monkeypatch.setenv("FAST_AGENT_HERDR_APP_MACHINE", "laptop")
    monkeypatch.setattr(nav, "hc_environment", lambda: HcEnvironment("t1", "own.sock", "hc"))
    monkeypatch.setattr(nav, "read_hc_core_id", lambda: "source-core")
    return spawn


_REMOTE_WINDOW = {
    "spaces": [
        {
            "id": "ci/sp3",
            "tabs": [{"id": "ci/tb3", "terminals": [{"terminal": "ci/t5", "pane": "p5"}]}],
        },
        {
            "id": "lab/sp1",
            "tabs": [
                {
                    "id": "lab/tb1",
                    "terminals": [
                        {"terminal": "lab/t1", "pane": "p0"},
                        {"terminal": "lab/t3", "pane": "p2"},
                    ],
                }
            ],
        },
        {
            "id": "sp1",
            "tabs": [
                {
                    "id": "tb1",
                    "terminals": [{"terminal": "t1", "pane": "p1"}],
                }
            ],
        },
    ]
}
_REMOTE_TERMINALS = (
    HerdrTerminal(address="t1", space_id="sp1", tab_id="tb1"),
    HerdrTerminal(address="t3", space_id="sp1", tab_id="tb1"),
    HerdrTerminal(address="t4", parent="t1"),
    HerdrTerminal(address="laptop/t1", space_id="sp1", tab_id="tb1"),
    HerdrTerminal(address="build/t5", space_id="sp3", tab_id="tb3"),
    HerdrTerminal(address="build/t7"),
)


@pytest.mark.parametrize(
    ("target", "expected", "action"),
    [
        ("t3", "lab/t3", "pane.focus"),
        ("laptop/t1", "t1", "pane.focus"),
        ("t4", "lab/t4", "terminal.peek"),
        ("build/t7", "ci/t7", "terminal.peek"),
    ],
)
async def test_remote_viewer_maps_addresses_by_core_identity(
    remote_viewer: AsyncMock, snapshot: AsyncMock, target: str, expected: str, action: str
) -> None:
    snapshot.return_value = _REMOTE_TERMINALS
    remote_viewer.side_effect = [*_peers(), _process(_REMOTE_WINDOW), _process({"ok": True})]

    assert await nav.navigate_herdr_terminal(target, peek=False) is None
    prefix = ("hc", "exec", "--on", "laptop", "--", "herdr-app")
    listing, navigate = remote_viewer.await_args_list[-2:]
    assert listing.args == (*prefix, "ls")
    assert navigate.args == (*prefix, "do", action, "--terminal", expected)
    assert navigate.kwargs["env"]["HC_SOCKET"] == "own.sock"
    assert "HC_TERMINAL_ID" not in navigate.kwargs["env"]


@pytest.mark.parametrize(
    "window",
    [
        # Viewer's bare t1 must not match caller's t1 when lab/t1 is absent
        {
            "spaces": [
                {
                    "id": "sp1",
                    "tabs": [{"id": "tb1", "terminals": [{"terminal": "t1", "pane": "p1"}]}],
                }
            ]
        },
        # lab/t1 with unprefixed space/tab ids must be rejected
        {
            "spaces": [
                {
                    "id": "sp1",
                    "tabs": [{"id": "tb1", "terminals": [{"terminal": "lab/t1", "pane": "p0"}]}],
                }
            ]
        },
    ],
)
async def test_remote_viewer_does_not_mix_bare_viewer_addresses_or_ids(
    remote_viewer: AsyncMock, snapshot: AsyncMock, window: dict[str, object]
) -> None:
    snapshot.return_value = _REMOTE_TERMINALS
    remote_viewer.side_effect = [
        *_peers(),
        _process(window),
    ]
    assert await nav.navigate_herdr_terminal("t3", peek=True)
    assert remote_viewer.await_count == 3


async def test_remote_viewer_never_falls_back_to_local_window(
    remote_viewer: AsyncMock, snapshot: AsyncMock
) -> None:
    remote_viewer.return_value = _process(
        {"machines": [{"name": "lab", "id": "wrong-core", "state": "connected"}]}
    )
    assert await nav.navigate_herdr_terminal("t3", peek=True)
    remote_viewer.assert_awaited_once()
    snapshot.assert_not_awaited()
    assert remote_viewer.await_args_list[0].args[:4] == ("hc", "exec", "--on", "laptop")


def _peers() -> list[Mock]:
    return [
        _process(
            {
                "machines": [
                    {"name": "lab", "id": "source-core", "state": "connected"},
                    {"name": "ci", "id": "build-core", "state": "connected"},
                ]
            }
        ),
        _process({"machines": [{"name": "build", "id": "build-core", "state": "connected"}]}),
    ]


async def test_viewer_cannot_peek_hidden_target_on_unverified_core(
    remote_viewer: AsyncMock, snapshot: AsyncMock
) -> None:
    snapshot.return_value = (
        HerdrTerminal("t1", space_id="sp1", tab_id="tb1"),
        HerdrTerminal("laptop/t1", space_id="other"),
        HerdrTerminal("laptop/t9"),
    )
    remote_viewer.side_effect = [*_peers(), _process(_REMOTE_WINDOW)]
    assert await nav.navigate_herdr_terminal("laptop/t9", peek=True)
    assert remote_viewer.await_args_list[-1].args[-1] == "ls"


async def test_worker_anchored_to_adopted_viewer_pane(
    remote_viewer: AsyncMock, snapshot: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HC_TERMINAL_ID", "t7")
    snapshot.return_value = (
        HerdrTerminal("t7", parent="laptop/t1"),
        HerdrTerminal("laptop/t1", space_id="sp1"),
        HerdrTerminal("t3", space_id="sp1", tab_id="tb1"),
    )
    remote_viewer.side_effect = [*_peers(), _process(_REMOTE_WINDOW), _process({"ok": True})]
    assert await nav.navigate_herdr_terminal("t3", peek=False) is None
    assert remote_viewer.await_args_list[-1].args[-3:] == ("pane.focus", "--terminal", "lab/t3")
