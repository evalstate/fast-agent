"""Incremental JSONL handling for harnesses that keep local transcripts."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.llm.usage_tracking import TurnUsage


def token_count(value: object) -> int:
    # CLI JSON is not trusted input. Do not accept booleans, coercions or
    # arbitrarily large integers in the pricing and rendering paths.
    if type(value) is not int or not 0 <= value <= 2**63 - 1:
        raise ValueError("Invalid CLI token count")
    return value


@dataclass(slots=True)
class JsonlUsage(ABC):
    path: Path
    session_id: str
    created_ms: int
    identified: bool = False
    offset: int = 0

    @abstractmethod
    def _usage(self, row: dict[str, Any]) -> TurnUsage | None:
        """Decode one record and advance any harness-specific state."""

    def _transcript_path(self) -> Path | None:
        return self.path

    def read_new(self) -> list[TurnUsage]:
        """Keep only completed observations. A partial last line is retried next time."""
        path = self._transcript_path()
        if path is None or not path.is_file():
            return []
        attempts = []
        with path.open("rb") as stream:
            stream.seek(self.offset)
            # Skip oversized records (for example embedded images) without
            # materializing their contents. Keep partial writes for next time.
            limit = 4 * 1024 * 1024
            while line := stream.readline(limit):
                if not line.endswith(b"\n"):
                    while len(line) == limit and not line.endswith(b"\n"):
                        line = stream.readline(limit)
                    if not line.endswith(b"\n"):
                        break
                    self.offset = stream.tell()
                    continue
                self.offset = stream.tell()
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        continue
                    call = self._usage(row)
                    if call is not None:
                        attempts.append(call)
                except (
                    ValueError,
                    KeyError,
                    TypeError,
                    AttributeError,
                    OverflowError,
                    RecursionError,
                ):
                    # Unsupported records must not hide later usage or leak chat content in logs.
                    continue
        return attempts

    def _new_timestamp(self, row: dict[str, Any]) -> float | None:
        timestamp = datetime.fromisoformat(row["timestamp"])
        if timestamp.tzinfo is None:
            return None
        seconds = timestamp.timestamp()
        # Resuming a CLI conversation must not charge its existing history.
        return seconds if seconds >= self.created_ms / 1000 else None
