"""Codex CLI: bind a unique open rollout and verify its session metadata."""

from __future__ import annotations

import os
import subprocess
import sys
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

from fast_agent.llm.provider_types import Provider
from fast_agent.llm.usage_tracking import (
    CompletionTokenUsage,
    PromptTokenUsage,
    TurnUsage,
    UsageSchema,
)

from ._jsonl import JsonlUsage, token_count


def _open_files(pid: int) -> set[Path]:
    """Run off the UI thread. No permissions, no lsof, or an exited process: no match."""
    if sys.platform == "linux":
        paths = set()
        for fd in Path(f"/proc/{pid}/fd").iterdir():
            with suppress(OSError):
                paths.add(fd.readlink())
        return paths

    # macOS ships lsof. Request NUL-delimited fields, not aligned, localized
    # output: a filename can contain spaces or even newlines.
    data = subprocess.check_output(
        ["/usr/sbin/lsof", "-nP", "-a", "-p", str(pid), "-F0pn"],
        stderr=subprocess.DEVNULL,
        timeout=1,
    )
    fields = [f.lstrip(b"\n") for f in data.split(b"\0")]
    if fields[0] != f"p{pid}".encode():
        return set()
    return {Path(os.fsdecode(f[1:])) for f in fields if f.startswith(b"n/")}


def discover(pid: int, created_ms: int) -> CodexUsage | None:
    sessions = (Path(os.getenv("CODEX_HOME") or Path.home() / ".codex") / "sessions").resolve()
    matches = [
        path
        for path in _open_files(pid)
        if path.match("rollout-*.jsonl")
        and path.resolve().is_relative_to(sessions)
        and path.is_file()
    ]
    # Multiple active threads in one process are ambiguous.
    if len(matches) != 1:
        return None
    path = matches[0]
    return CodexUsage(path, str(UUID(path.stem[-36:])), created_ms)


@dataclass(slots=True)
class CodexUsage(JsonlUsage):
    _model: str | None = None
    _previous_total: int = 0

    def _usage(self, row: dict[str, Any]) -> TurnUsage | None:
        payload = row["payload"]
        if row["type"] == "session_meta":
            self.identified = payload.get("id") == self.session_id and payload.get("source") in (
                "cli",
                "exec",
            )
            self._model = None
        if not self.identified:
            return None
        if row["type"] == "turn_context":
            self._model = payload.get("model") if self._new_timestamp(row) is not None else None
        if row["type"] != "event_msg" or payload.get("type") != "token_count":
            return None
        info = payload.get("info")
        if not info:
            return None
        # Rate-limit updates re-emit the last usage. Use the cumulative counter
        # solely for deduplication, including observations before a resume.
        total = token_count(info["total_token_usage"]["total_tokens"])
        if total <= self._previous_total:
            return None
        self._previous_total = total
        timestamp = self._new_timestamp(row)
        if timestamp is None or not self._model:
            return None
        usage = info["last_token_usage"]
        return TurnUsage(
            provider=Provider.CODEX_RESPONSES,
            usage_schema=UsageSchema.OPENAI_RESPONSES,
            model=self._model,
            cost_is_approx=True,
            timestamp=timestamp,
            prompt=PromptTokenUsage(
                total=token_count(usage["input_tokens"]),
                cache_read=token_count(usage.get("cached_input_tokens", 0)),
                cache_write=token_count(usage.get("cache_write_input_tokens", 0)),
            ),
            completion=CompletionTokenUsage(
                total=token_count(usage["output_tokens"]),
                reasoning=token_count(usage.get("reasoning_output_tokens", 0)),
            ),
        )
