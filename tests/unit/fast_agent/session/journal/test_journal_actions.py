"""A checkpoint is a dispatch boundary, not permission to repeat a tool."""

from __future__ import annotations

import pytest

from fast_agent.session.journal.projection import Conflict, replay
from fast_agent.session.journal.records import Batch, Initialized, Receipt, Revised, Root


def test_reused_call_ids_and_partial_interruption() -> None:
    log = [Batch(instance="session", events=(Initialized(agent="a", revision="0", root=Root()),))]
    view = replay("session", log)

    def step(cause, *, pending=(), outcomes=(), order=()):
        update = Revised(
            cursor=view.cursor("a"),
            revision=str(len(log)),
            turn="1",
            cause=cause,
            root=Root(),
            pending=pending,
            receipts=tuple(
                Receipt(call=c, outcome=o, order=order[i] if order else None)
                for i, (c, o) in enumerate(outcomes)
            ),
        )
        batch = Batch(instance="session", events=(update,))
        next_view = view.apply(batch)
        log.append(Batch.model_validate_json(batch.encoded()))
        assert next_view == replay("session", log)
        return next_view

    view = step("prompt")
    with pytest.raises(Conflict):
        step("checkpoint", pending=("1", "1"))
    view = step("checkpoint", pending=("1",))
    with pytest.raises(Conflict):
        step("completed")
    view = step("checkpoint", outcomes=(("1", "completed"),))
    view = step("checkpoint", pending=("1", "2"))
    for invalid in [
        (("2", "error"),),
        (("1", "error"), ("1", "error")),
        (("2", "error"), ("1", "error")),
    ]:
        with pytest.raises(Conflict):
            step("failed", outcomes=invalid)
    partial = (("1", "error"), ("2", "unknown"))
    with pytest.raises(Conflict):
        step("completed", outcomes=partial)
    for order in [(2, None), (1, 1), (1, 2)]:
        with pytest.raises(Conflict, match="completion order"):
            step("cancelled", outcomes=partial, order=order)
    view = step("cancelled", outcomes=partial, order=(1, None))
    assert view.agents["a"].head().receipts[1].outcome == "unknown"
    assert not view.agents["a"].head().pending
    assert view.turns("a") == ("1",)
    assert view.rewind("a", "1").base == "0"
