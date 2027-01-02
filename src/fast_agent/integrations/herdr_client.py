"""Async adapter for local fast-agent workers managed by herdr-core."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict, cast
from urllib.parse import quote

from fast_agent import trace
from fast_agent.integrations.hc_children import (
    HERDR_WORKER_PARENT_LABEL,
    hc_environment,
    is_delegated_template,
)

_ADDRESS = re.compile(r"t[0-9][0-9a-z]*")
_NAME = re.compile(r"[a-z0-9_][a-z0-9_-]{0,31}")
_TEMPLATE = re.compile(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*")
_TEMPLATE_APPS = ("claude", "claude-code", "codex", "pi", "opencode", "gemini", "copilot")
_READY_SECONDS = 60


class HerdrSendResult(TypedDict):
    status: Literal["sent"]
    address: str
    started: bool | None


class HerdrDelegateResult(HerdrSendResult):
    name: str
    parent: str
    template: NotRequired[str]


class HerdrTerminal(TypedDict):
    """Stable fields of an hc ls row; retain any additional fields from hc."""

    address: str
    parent: str
    name: NotRequired[str | None]
    state: NotRequired[str]


class HerdrTemplate(TypedDict):
    name: str
    description: str


class HerdrListResult(TypedDict):
    self: str
    terminals: list[HerdrTerminal]
    templates: NotRequired[list[HerdrTemplate]]


class HerdrReadResult(TypedDict):
    address: str
    text: str
    truncated: bool
    why: str | None


class HerdrCloseResult(TypedDict):
    status: Literal["closed"]
    address: str


def _address(value: object) -> str:
    if not isinstance(value, str) or not _ADDRESS.fullmatch(value):
        raise ValueError("Expected a local hc terminal address (e.g. t7).")
    return value


def _check_message(text: str) -> None:
    if not text.strip() or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", text):
        raise ValueError("Provide non-blank text without terminal control characters.")
    if len(text.encode()) > 64_000:
        raise ValueError("Message too long; send a path to a file instead.")


def _directory(base: Path, cwd: str | None) -> str:
    if cwd is not None and (not cwd.strip() or not cwd.isprintable()):
        raise ValueError("Invalid working directory.")
    path = (base / Path(cwd or ".").expanduser()).resolve()
    if not path.is_dir():
        raise ValueError(f"Not a directory: {path}")
    return str(path)


def _entrypoint() -> list[str]:
    # hc launches from the core's environment, not necessarily this venv's PATH.
    script = Path(sys.argv[0])
    if script.is_absolute() and script.stem in ("fast-agent", "fast-agent-mcp"):
        return [str(script)]
    if script.name == "__main__.py" and script.parent.name == "cli":
        return [sys.executable, "-m", "fast_agent.cli"]
    return [shutil.which("fast-agent") or "fast-agent"]


class HerdrClient:
    """One tool invocation, pinned to the caller's local core and terminal."""

    def __init__(self) -> None:
        env = hc_environment()
        if env is None or not _ADDRESS.fullmatch(env.terminal_id):
            raise RuntimeError("Herdr tools require an active local hc terminal and hc on PATH.")
        self.caller = env.terminal_id
        self.env = {**os.environ, "HC_SOCKET": env.socket_path}
        self.exe = env.executable

    async def _call(self, command: str, *args: str, timeout: float = 15) -> dict[str, Any]:
        proc = await asyncio.create_subprocess_exec(
            self.exe,
            command,
            "--json",
            *args,
            env=self.env,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            async with asyncio.timeout(timeout):
                out, err = await proc.communicate()
        except TimeoutError as exc:
            raise RuntimeError(f"hc {command} timed out") from exc
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.communicate()
        if proc.returncode:
            detail = err.decode(errors="replace").strip()[:1000]
            raise RuntimeError(f"hc {command} failed ({proc.returncode}): {detail}")
        try:
            data = json.loads(out)
        except ValueError as exc:
            raise RuntimeError(f"Invalid JSON from hc {command}") from exc
        if not isinstance(data, dict) or "error" in data:
            raise RuntimeError(f"Unexpected hc {command} response")
        return data

    async def _get(self, target: str) -> dict[str, Any]:
        if not _NAME.fullmatch(target):
            raise ValueError("Use a local hc terminal name or address.")
        info = await self._call("get", target)
        address = _address(info.get("address"))
        expected = address if _ADDRESS.fullmatch(target) else info.get("name")
        if expected != target:
            raise RuntimeError("hc returned a different terminal.")
        return info

    def _is_child(self, info: dict[str, Any]) -> bool:
        address = info.get("address")
        return (
            info.get("parent") == self.caller
            and isinstance(address, str)
            and _ADDRESS.fullmatch(address) is not None
            and address != self.caller
        )

    async def _child(self, target: str) -> dict[str, Any]:
        info = await self._get(target)
        if not self._is_child(info):
            raise ValueError("Target must be a direct child of this terminal.")
        return info

    async def children(self) -> HerdrListResult:
        trace.canonical("task_list", task_type="herdr")
        result = await self._call("ls")
        rows = result.get("terminals")
        if not isinstance(rows, list):
            raise RuntimeError("Unexpected hc ls response")
        return {
            "self": self.caller,
            "terminals": [
                cast("HerdrTerminal", row)
                for row in rows
                if isinstance(row, dict) and self._is_child(row)
            ],
        }

    async def templates(self) -> list[HerdrTemplate]:
        rows = (await self._call("templates")).get("templates")
        if not isinstance(rows, list):
            raise RuntimeError("Unexpected hc templates response")
        return [
            {"name": row["name"], "description": row.get("description", "")}
            for row in rows
            if isinstance(row, dict)
            and not row.get("error")
            and isinstance(row.get("command"), str)
            and row["command"].strip()
            and isinstance(row.get("name"), str)
            and _TEMPLATE.fullmatch(row["name"])
            and isinstance(row.get("description", ""), str)
        ]

    async def read(self, target: str, lines: int, max_chars: int) -> HerdrReadResult:
        if not 0 <= lines <= 200 or not 1 <= max_chars <= 32_000:
            raise ValueError("Use 0–200 history lines and 1–32000 characters.")
        info = await self._child(target)
        trace.canonical("task_status", task_id=info["address"], wait=False)
        result = await self._call("read", info["address"], "--lines", str(lines))
        text = result.get("text")
        if not isinstance(text, str):
            raise RuntimeError("Unexpected hc read response")
        return {
            "address": info["address"],
            "text": text[-max_chars:],
            "truncated": len(text) > max_chars or not result.get("complete"),
            "why": result.get("why"),
        }

    async def close(self, target: str) -> HerdrCloseResult:
        info = await self._child(target)
        address = info["address"]
        if info.get("state") == "live":
            await self._call("kill", address)
        elif info.get("state") != "finished":
            raise RuntimeError(f"Unknown terminal state for {address}; not closing.")
        await self._call("rm", address)
        return {"status": "closed", "address": address}

    async def _ready(self, address: str) -> None:
        # A message to the caller can interrupt startup; it is not readiness.
        try:
            async with asyncio.timeout(_READY_SECONDS):
                for _ in range(12):
                    wait = await self._call("wait", address, "--timeout", "10")
                    reason, status = wait.get("reason"), wait.get("status")
                    if reason == "exit" or status in ("error", "blocked"):
                        raise RuntimeError(f"{address} startup failed: {reason}, {status}")
                    if reason in ("message", "timeout"):
                        continue
                    if reason in ("status", None) and status == "idle":
                        return
                    raise RuntimeError(f"Unexpected hc wait result: {reason}, {status}")
        except TimeoutError:
            pass
        raise RuntimeError(f"{address} did not become ready in time")

    async def send(
        self, target: str, message: str, *, parent: str | None = None
    ) -> HerdrSendResult:
        _check_message(message)
        if parent is None:
            info = await self._child(target)
        else:
            # A CLI argument alone is not evidence of the parent relationship.
            if (
                _address(parent) == self.caller
                or (await self._get(self.caller)).get("parent") != parent
            ):
                raise ValueError("Worker parent does not match the local hc terminal's parent.")
            info = await self._get(parent)
            if target != parent and target != info.get("name"):
                raise ValueError("A worker can only send to its parent.")

        trace.canonical(
            "message_send",
            sender={"name": self.caller},
            recipients=[{"name": info["address"]}],
            message=message,
        )
        return await self._deliver(info, message, initial=False)

    async def _deliver(
        self, info: dict[str, Any], message: str, *, initial: bool
    ) -> HerdrSendResult:
        status = info.get("status")
        template_child = not initial and self._is_child(info) and is_delegated_template(info)
        if (
            info.get("state") != "live"
            or not isinstance(status, dict)
            or not (
                status.get("app") == "fast-agent"
                or (template_child and status.get("app") in _TEMPLATE_APPS)
            )
            or status.get("state") not in ("idle", "working")
            or (initial and status["state"] != "idle")
        ):
            raise ValueError(
                "Target must be a live fast-agent or delegated agent, idle for the initial brief."
            )
        address = info["address"]
        # --if prevents typing into a shell if the foreground agent has exited.
        result = await self._call(
            "send", "--if", status["state"], "--", address, message, timeout=75
        )
        return {"status": "sent", "address": address, "started": result.get("started")}

    async def _launch(
        self,
        name: str,
        brief: str,
        base: Path,
        cwd: str | None,
        *,
        command: list[str],
        template: str | None = None,
        atif2_with_session: bool = False,
    ) -> dict[str, Any]:
        if not _NAME.fullmatch(name) or _ADDRESS.fullmatch(name):
            raise ValueError("Use a non-address name (1–32 lowercase letters, digits, _ or -).")
        _check_message(brief)
        directory = await asyncio.to_thread(_directory, base, cwd)
        options = []
        if template is not None:
            # An unknown template is an executable name to hc, not a lookup error.
            if not _TEMPLATE.fullmatch(template) or not any(
                row["name"] == template for row in await self.templates()
            ):
                raise ValueError("Choose an installed template from herdr_list(templates=True).")
            options = ["--label", f"{HERDR_WORKER_PARENT_LABEL}={self.caller}"]

        # Only the built-in entrypoint accepts our flags. Templates own their
        # argv; local fast-agent templates discover capture via the live session.
        output = trace.worker_output() if template is None else None
        if output is not None:
            command.extend(("--atif2", str(output)))
            if atif2_with_session:
                command.append("--atif2-with-session")

        # Finish collecting the stable ID even if cancelled during launch.
        launch = asyncio.create_task(
            self._call(
                "run",
                "--bg",
                "--cwd",
                directory,
                "--name",
                name,
                *options,
                "--",
                *command,
                timeout=135 if template else 15,
            )
        )
        try:
            child = await asyncio.shield(launch)
            address = _address(child.get("address"))
            if address == self.caller or child.get("parent") != self.caller:
                raise RuntimeError(f"hc run returned an unrelated terminal ({address})")
        except asyncio.CancelledError as exc:
            try:
                child = await launch
                await self.close(_address(child.get("address")))
            except (ValueError, OSError, RuntimeError) as cleanup:
                exc.add_note(f"Launch cleanup failed: {cleanup}. Check herdr_list for {name}.")
            raise
        except (ValueError, OSError, RuntimeError) as exc:
            raise RuntimeError(f"{exc}. Check herdr_list for {name} before retrying.") from exc

        trace.worker_launched(
            address,
            name,
            brief,
            uri=f"{quote(output.parent.name)}/{quote(output.name)}" if output else None,
        )
        return child

    async def delegate_template(
        self, name: str, brief: str, template: str, *, base: Path, cwd: str | None
    ) -> HerdrDelegateResult:
        message = (
            f'{brief}\n\nReport when done or stuck via hc send {self.caller} "...". '
            "Then end your turn."
        )
        child = await self._launch(
            name, brief, base, cwd, command=[template, message], template=template
        )
        receipt = child.get("first_message")
        if (
            child.get("template") != template
            or not isinstance(receipt, dict)
            or receipt.get("sent") is not True
        ):
            raise RuntimeError(
                f"Template delivery not confirmed. Inspect {child['address']} with herdr_read "
                "before retrying."
            )
        return {
            "status": "sent",
            "address": child["address"],
            "name": name,
            "parent": self.caller,
            "template": template,
            "started": receipt.get("started"),
        }

    async def spawn(
        self,
        name: str,
        brief: str,
        *,
        base: Path,
        cwd: str | None,
        model: str | None,
        config_path: str | None,
        home: str | None,
        no_home: bool,
        session_history: bool = False,
    ) -> HerdrDelegateResult:
        command = [
            *_entrypoint(),
            "go",
            "--name",
            name,
            "--shell",
            "--no-subagents",
            "--herdr-worker-parent",
            self.caller,
        ]
        if model is not None:
            if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.:/@+?=&%-]{0,255}", model):
                raise ValueError("Provide a single provider.model identifier.")
            command.extend(("--model", model))
        # Changing the worker's cwd must not select a different project config.
        if config_path:
            command.extend(("--config-path", str(Path(config_path).absolute())))
        if no_home:
            command.append("--no-home")
        elif home:
            command.extend(("--home", home))
        child = await self._launch(
            name,
            brief,
            base,
            cwd,
            command=command,
            atif2_with_session=session_history and not no_home,
        )
        address = child["address"]
        message = (
            f'{brief}\n\nReport when done or stuck via herdr_send(target="{self.caller}", '
            f'message="...") or hc send {self.caller} "...". Then end your turn.'
        )

        try:
            await self._ready(address)
            sent = await self._deliver(await self._child(address), message, initial=True)
            return {**sent, "name": name, "parent": self.caller}
        except (asyncio.CancelledError, ValueError, OSError, RuntimeError) as exc:
            try:
                await self.close(address)
            except (ValueError, OSError, RuntimeError) as cleanup:
                if isinstance(exc, asyncio.CancelledError):
                    exc.add_note(f"Check {address}: cleanup failed: {cleanup}")
                    raise exc from cleanup
                raise RuntimeError(f"{exc}; check {address}: cleanup failed: {cleanup}") from exc
            if isinstance(exc, asyncio.CancelledError):
                raise
            raise RuntimeError(f"{exc}; closed {name} ({address}).") from exc
