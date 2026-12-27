"""Exit must be safe to decline, including after the last explicit collection."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from fast_agent.cli import fast_exit
from fast_agent.core.exit_status import block_fast_exit, exit_status, mark_exit_ready


@pytest.mark.parametrize(
    "scenario",
    ["clean", "failed", "terminal_changed", "other_thread", "gc_changed", "late_veto"],
)
def test_final_checks_before_freeze(monkeypatch: pytest.MonkeyPatch, scenario: str) -> None:
    # Exercise the hook without changing the test interpreter's GC or exit handlers.
    hooks = []
    monkeypatch.setattr(
        fast_exit, "atexit", SimpleNamespace(register=hooks.append, unregister=hooks.remove)
    )
    state = SimpleNamespace(terminal="cooked", threads=1, frozen=375)
    monkeypatch.setattr(fast_exit, "_terminal_state", lambda _: state.terminal)
    monkeypatch.setattr(fast_exit, "threading", SimpleNamespace(active_count=lambda: state.threads))
    gc = Mock(
        get_freeze_count=lambda: state.frozen,
        get_debug=lambda: 0,
        isenabled=lambda: True,
        garbage=[],
    )
    monkeypatch.setattr(fast_exit, "gc", gc)

    def run() -> None:
        if scenario == "failed":
            block_fast_exit("cleanup")
        elif scenario == "terminal_changed":
            state.terminal = "raw"
        elif scenario == "other_thread":
            state.threads += 1
        elif scenario == "gc_changed":
            state.frozen += 1
        elif scenario == "late_veto":
            gc.collect.side_effect = lambda: block_fast_exit("late_failure")
        for phase in ("outputs", "runtime", "runner"):
            mark_exit_ready(phase)

    fast_exit.run_standalone(run, "auto")
    assert exit_status.get() is None
    for hook in reversed(hooks):
        hook()
    if scenario == "clean":
        gc.collect.assert_called_once()
        gc.freeze.assert_called_once()
    else:
        gc.freeze.assert_not_called()
