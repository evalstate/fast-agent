"""Only eligible interactive launches after an upgrade earn a one-time link."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
import typer

from fast_agent.cli.commands import go
from fast_agent.cli.support_notice import record_live_start, support_notice_home

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture
def home(tmp_path: Path) -> Iterator[Path]:
    token = support_notice_home.set(tmp_path)
    try:
        yield tmp_path
    finally:
        support_notice_home.reset(token)


def test_first_install_and_downgrades_do_not_count(home: Path) -> None:
    for version in ("0.11.9", "0.11.9", "0.11.9", "0.11.8", "0.11.9", "0.12.0rc1"):
        assert not record_live_start(version, update_available=False)

    assert not record_live_start("0.11.10", update_available=False)
    assert not record_live_start("0.11.10", update_available=False)
    assert record_live_start("0.11.10", update_available=False)

    for version in ("0.11.10", "0.12.0", "0.12.0", "0.12.0"):
        assert not record_live_start(version, update_available=False)


def test_defer_to_real_update_without_consuming_link(home: Path) -> None:
    for version in ("1.0", "1.1", "1.1", "1.1"):
        assert not record_live_start(version, update_available=True)
    assert record_live_start("1.1", update_available=False)
    assert not record_live_start("1.1", update_available=False)


def test_unavailable_state_does_not_interrupt_startup(home: Path) -> None:
    (home / "state").write_text("not a directory", encoding="utf-8")
    assert not record_live_start("0.12.0", update_available=False)


def test_notice_uses_global_home_independently_of_daily_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr("fast_agent.integrations.hc_children.is_hc_child_terminal", lambda: False)
    monkeypatch.setattr("fast_agent.cli.update_check.check_for_update_notice", lambda **kw: None)
    request = Mock(is_repl=True, quiet=False, no_home=False)
    versions = ["0.11.0", "0.12.0", "0.12.0", "0.12.0"]
    shown = []
    for index, version in enumerate(versions):
        ctx = typer.Context(typer.main.get_command(go.app))
        with ctx:
            ctx.obj = {"original_fast_agent_home": str(tmp_path)}
            go._resolve_request_update_notice(
                ctx=ctx, request=request, home=tmp_path / f"project-{index}"
            )
            shown.append(record_live_start(version, update_available=False))
        assert support_notice_home.get() is None
    assert shown == [False, False, False, True]


@pytest.mark.parametrize(
    "reason", ["CI", "no_update_check", "no_home", "quiet", "one_shot", "child", "pipe"]
)
def test_ineligible_launch_does_not_record_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    monkeypatch.setenv("CI", "true" if reason == "CI" else "")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: reason != "pipe")
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(
        "fast_agent.integrations.hc_children.is_hc_child_terminal", lambda: reason == "child"
    )
    monkeypatch.setattr("fast_agent.cli.update_check.check_for_update_notice", lambda **kw: None)
    request = Mock(
        is_repl=reason != "one_shot", quiet=reason == "quiet", no_home=reason == "no_home"
    )
    ctx = typer.Context(typer.main.get_command(go.app))
    with ctx:
        ctx.obj = {
            "original_fast_agent_home": str(tmp_path),
            "no_update_check": reason == "no_update_check",
        }
        go._resolve_request_update_notice(ctx=ctx, request=request, home=tmp_path)
        assert support_notice_home.get() is None
