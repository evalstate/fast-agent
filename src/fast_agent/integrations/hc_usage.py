"""Experimental, explicitly metered local Herdr workers.

Run inside ``hc run`` with ``python -m fast_agent.integrations.hc_usage claude|codex ...``.
The native CLI owns the PTY. Only its end-of-turn callback reads its own
transcript; the parent sees an append-only stream of sanitized usage records.
"""

from __future__ import annotations

import json
import os
import shlex
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ValidationError

from fast_agent.llm.provider_types import Provider
from fast_agent.llm.usage_tracking import (
    CompletionTokenUsage,
    PromptTokenUsage,
    TurnUsage,
    UsageSchema,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from fast_agent.session.subagent_runs import HcChildLedgerSnapshot


class _Worker(BaseModel):
    harness: Literal["claude", "codex"]
    agent: str
    name: str
    terminal: str


class _Turn(BaseModel):
    id: str
    attempts: tuple[TurnUsage, ...]


def _events(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            record = json.loads(line)
            if isinstance(record, dict):
                yield record


def _claude(event: dict[str, Any]) -> _Turn:
    prompt_id = str(UUID(event["prompt_id"]))
    session_id = str(UUID(event["session_id"]))
    path = Path(event["transcript_path"])
    if path.name != f"{session_id}.jsonl" or event["hook_event_name"] != "Stop":
        raise ValueError("not a Claude session transcript")
    active = False
    calls: dict[str, TurnUsage] = {}
    for row in _events(path):
        if row.get("sessionId") != session_id or row.get("isSidechain"):
            continue
        if row.get("type") == "user" and row.get("promptId"):
            active = row["promptId"] == prompt_id
        if not active or row.get("type") != "assistant" or not row.get("requestId"):
            continue
        message = row["message"]
        usage = message["usage"]
        read = usage.get("cache_read_input_tokens", 0)
        write = usage.get("cache_creation_input_tokens", 0)
        fresh = usage["input_tokens"]
        creation = usage.get("cache_creation") or {}
        # Thinking, text and tool blocks can repeat one billed request.
        calls[row["requestId"]] = TurnUsage(
            provider=Provider.ANTHROPIC,
            usage_schema=UsageSchema.ANTHROPIC,
            model=message["model"],
            cost_is_approx=True,
            prompt=PromptTokenUsage(
                total=fresh + read + write, uncached=fresh, cache_read=read, cache_write=write
            ),
            completion=CompletionTokenUsage(total=usage["output_tokens"]),
            raw_usage={
                "cache_creation": {
                    k: creation[k]
                    for k in ("ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")
                    if k in creation
                },
                "speed": usage.get("speed"),
            },
        )
    return _Turn(id=prompt_id, attempts=tuple(calls.values()))


def _codex(event: dict[str, Any]) -> _Turn:
    thread = str(UUID(event["thread-id"]))
    turn = str(UUID(event["turn-id"]))
    home = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
    # Ignore auxiliary notifications without a saved rollout. Never guess
    # which thread is active from cwd, mtime or the most recent conversation.
    path = next((home / "sessions").glob(f"*/*/*/rollout-*-{thread}.jsonl"), None)
    attempts: list[TurnUsage] = []
    model = None
    verified = False
    previous = 0
    if path is not None:
        for row in _events(path):
            payload = row["payload"]
            if row["type"] == "session_meta":
                if payload["id"] != thread:
                    raise ValueError("wrong rollout")
                verified = True
            if verified and row["type"] == "turn_context":
                model = payload["model"] if payload["turn_id"] == turn else None
            if row["type"] != "event_msg":
                continue
            if payload.get("type") == "task_complete":
                model = None
            if payload.get("type") != "token_count" or not (info := payload.get("info")):
                continue
            # Rate limit refreshes repeat the last token_count. Only charge a
            # new observation and never add the cumulative count to the delta.
            total = info["total_token_usage"]["total_tokens"]
            if total == previous:
                continue
            previous = total
            if not model:
                continue
            usage = info["last_token_usage"]
            attempts.append(
                TurnUsage(
                    provider=Provider.CODEX_RESPONSES,
                    usage_schema=UsageSchema.OPENAI_RESPONSES,
                    model=model,
                    cost_is_approx=True,
                    prompt=PromptTokenUsage(
                        total=usage["input_tokens"],
                        cache_read=usage.get("cached_input_tokens", 0),
                        cache_write=usage.get("cache_write_input_tokens", 0),
                    ),
                    completion=CompletionTokenUsage(
                        total=usage["output_tokens"], reasoning=usage.get("reasoning_output_tokens")
                    ),
                )
            )
    return _Turn(id=turn, attempts=tuple(attempts))


def _record() -> None:
    path = Path(os.environ["FAST_AGENT_HC_LEDGER"])
    with path.open("rb") as f:
        worker = _Worker.model_validate_json(f.readline())
    if worker.terminal != os.environ.get("HC_TERMINAL_ID"):
        return
    turn = (
        _claude(json.load(sys.stdin))
        if worker.harness == "claude"
        else _codex(json.loads(sys.argv[2]))
    )
    if turn.attempts:
        with path.open("ab", buffering=0) as out:
            out.write(turn.model_dump_json(exclude_computed_fields=True).encode() + b"\n")


def harness_ledgers(directory: Path, agent: str | None) -> Iterator[HcChildLedgerSnapshot]:
    from fast_agent.session.subagent_runs import HcChildLedgerSnapshot

    for path in sorted((directory / "hc-usage").glob("*.jsonl")):
        try:
            with path.open("rb") as stream:
                worker = _Worker.model_validate_json(stream.readline())
                if agent is not None and agent != worker.agent:
                    continue
                turns: dict[str, _Turn] = {}
                for line in stream:
                    if not line.endswith(b"\n"):
                        break
                    try:
                        turn = _Turn.model_validate_json(line)
                    except ValidationError:
                        continue
                    turns.setdefault(turn.id, turn)
        except (ValueError, OSError):
            continue
        if turns:
            yield HcChildLedgerSnapshot(
                child_session_id=f"hc-usage:{path.stem}",
                display_name=worker.name,
                running=False,
                attempts=tuple(a for t in turns.values() for a in t.attempts),
                harness=worker.harness,
            )


def _launch(harness: str, args: list[str]) -> None:
    from fast_agent.cli.runtime.hc_recovery import resolve_live_hc_parent

    if harness not in ("claude", "codex"):
        raise SystemExit("Expected claude or codex followed by native CLI arguments")
    parent = resolve_live_hc_parent()
    if not parent:
        raise SystemExit("No verified local fast-agent parent; start with hc run")
    worker = _Worker(
        harness=harness,
        agent=parent.parent_agent_name,
        name=parent.hc_name or parent.hc_terminal_id,
        terminal=parent.hc_terminal_id,
    )
    directory = parent.parent_session_dir / "hc-usage"
    directory.mkdir(mode=0o700, exist_ok=True)
    path = directory / f"{uuid4()}.jsonl"
    with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as out:
        print(worker.model_dump_json(), file=out)
    os.environ["FAST_AGENT_HC_LEDGER"] = str(path)
    callback = [sys.executable, "-I", "-m", "fast_agent.integrations.hc_usage", "--record"]
    if harness == "claude":
        hook = {"type": "command", "command": shlex.join(callback)}
        flags = ["--settings", json.dumps({"hooks": {"Stop": [{"hooks": [hook]}]}})]
    else:
        flags = ["--no-daemon", "-c", "notify=" + json.dumps(callback)]
    os.execvp(harness, [harness, *flags, *args])


if __name__ == "__main__":
    if sys.argv[1:2] == ["--record"]:
        try:
            _record()
        except (OSError, KeyError, ValueError, TypeError, IndexError, AttributeError):
            # Never leak a prompt or block worker completion on a changed CLI schema.
            print("Skipped unreadable worker usage", file=sys.stderr)
    else:
        _launch(sys.argv[1] if len(sys.argv) > 1 else "", sys.argv[2:])
