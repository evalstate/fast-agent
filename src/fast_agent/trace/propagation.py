"""Local handoff between independent recorders. Never serialize paths into ATIF."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4


@dataclass(frozen=True, slots=True)
class TraceContext:
    output: Path
    run_id: str
    root_run_id: str

    def to_dict(self) -> dict[str, str]:
        return {"output": str(self.output), "run_id": self.run_id, "root_run_id": self.root_run_id}


def new_context(output: Path, parent: TraceContext | None) -> TraceContext:
    run_id = uuid4().hex
    return TraceContext(output.absolute(), run_id, parent.root_run_id if parent else run_id)


def read_context(raw: object) -> TraceContext | None:
    """Ignore malformed or older advertisements without losing session nesting."""
    if not isinstance(raw, dict):
        return None
    output = raw.get("output")
    run = raw.get("run_id")
    root = raw.get("root_run_id")
    if (
        not isinstance(output, str)
        or "\x00" in output
        or not output.endswith((".atif.jsonl", ".atif.jsonl.gz"))
        or not Path(output).is_absolute()
        or not isinstance(run, str)
        or not re.fullmatch("[a-f0-9]{32}", run)
        or not isinstance(root, str)
        or not re.fullmatch("[a-f0-9]{32}", root)
    ):
        return None
    return TraceContext(Path(output), run, root)
