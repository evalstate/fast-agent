"""Bubblewrap-backed shell and filesystem environment for a local workspace."""

from __future__ import annotations

import asyncio
import json
import shlex
import shutil
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from fast_agent.core.logging.logger import get_logger
from fast_agent.tools.execution_environment import (
    EnvironmentFileEntry,
    ShellExecutionRequest,
    ShellRuntimeInfo,
)
from fast_agent.tools.local_shell_executor import LocalShellExecutor

if TYPE_CHECKING:
    from collections.abc import Mapping

    from fast_agent.tools.execution_environment import ShellExecution, ShellExecutionCallbacks

_PYTHON = "/usr/bin/python3"
_SYSTEM_PATHS = ("/usr", "/bin", "/lib", "/lib64", "/etc/ld.so.cache")


class BubblewrapEnvironment:
    """Expose one offline workspace through a fresh Bubblewrap sandbox per operation."""

    def __init__(
        self,
        *,
        workspace: Path,
        timeout_seconds: float = 90,
        warning_interval_seconds: int = 30,
        read_only: bool = False,
    ) -> None:
        self._workspace = workspace.resolve()
        if not self._workspace.is_dir() or self._workspace == Path("/"):
            raise ValueError("Bubblewrap requires a workspace directory other than /")
        self._workspace_read_only = read_only
        self._binary = shutil.which("bwrap")
        self._executor = LocalShellExecutor(
            logger=get_logger(__name__),
            timeout_seconds=timeout_seconds,
            warning_interval_seconds=warning_interval_seconds,
            working_directory=self._workspace,
        )

    @property
    def cwd(self) -> str:
        return str(self._workspace)

    def runtime_info(self) -> ShellRuntimeInfo:
        return ShellRuntimeInfo(
            name="bubblewrap-workspace-v1",
            path=self._binary,
            kind="bubblewrap",
            provider="bubblewrap",
        )

    async def open(self) -> None:
        if self._binary is None:
            raise RuntimeError(
                "Bubblewrap environment requires 'bwrap' on Linux; no unsandboxed fallback is used."
            )
        probe = await self.execute(
            ShellExecutionRequest(
                command=f"{_PYTHON} -I -c 'print(\"sandbox-ready\")'",
                timeout=10,
            )
        )
        if probe.result.exit_code != 0 or probe.result.stdout.strip() != "sandbox-ready":
            detail = probe.result.stderr.strip()
            raise RuntimeError(f"Bubblewrap preflight failed: {detail or 'unexpected output'}")

    async def close(self) -> None:
        await self._executor.close()

    async def execute(
        self,
        request: ShellExecutionRequest,
        *,
        callbacks: ShellExecutionCallbacks | None = None,
    ) -> ShellExecution:
        if request.detach or not request.terminate_on_cancel:
            raise ValueError("Bubblewrap environment does not support detached processes")

        cwd = self._resolve_workspace_path(request.cwd or self.cwd)
        argv = [
            *self._prefix(request.env),
            "--chdir",
            str(cwd),
            "--",
            "/bin/sh",
            "-c",
            request.command,
        ]
        return await self._executor.execute(
            replace(
                request, command="exec " + shlex.join(argv), cwd=str(self._workspace), env=None
            ),
            callbacks=callbacks,
        )

    def resolve_path(self, path: str) -> str:
        return str(self._resolve_workspace_path(path))

    async def read_text(self, path: str) -> str:
        return await self._filesystem(
            "import sys\n"
            "with open(sys.argv[1], encoding='utf-8', newline='') as f: sys.stdout.write(f.read())",
            self.resolve_path(path),
        )

    async def write_text(self, path: str, content: str) -> None:
        await self._filesystem(
            "import sys; from pathlib import Path; p=Path(sys.argv[1]); "
            "p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(sys.stdin.buffer.read())",
            self.resolve_path(path),
            stdin=content.encode("utf-8"),
        )

    async def exists(self, path: str) -> bool:
        output = await self._filesystem(
            "import sys; from pathlib import Path; print(Path(sys.argv[1]).exists())",
            self.resolve_path(path),
        )
        return output.strip() == "True"

    async def list_dir(self, path: str) -> list[EnvironmentFileEntry]:
        output = await self._filesystem(
            "import json,sys; from pathlib import Path; "
            "kind=lambda p: 'directory' if p.is_dir() else 'file' if p.is_file() else 'other'; "
            "print(json.dumps([(str(p),kind(p)) for p in Path(sys.argv[1]).iterdir()]))",
            self.resolve_path(path),
        )
        return [
            EnvironmentFileEntry(path=item_path, name=Path(item_path).name, kind=kind)
            for item_path, kind in json.loads(output)
        ]

    async def mkdir(self, path: str) -> None:
        await self._filesystem(
            "import sys; from pathlib import Path; "
            "Path(sys.argv[1]).mkdir(parents=True,exist_ok=True)",
            self.resolve_path(path),
        )

    async def remove(self, path: str) -> None:
        await self._filesystem(
            "import sys; from pathlib import Path; Path(sys.argv[1]).unlink()",
            self.resolve_path(path),
        )

    def _prefix(self, request_env: Mapping[str, str] | None) -> list[str]:
        if self._binary is None:
            raise RuntimeError("Bubblewrap environment is not available")
        args = [
            self._binary,
            "--unshare-all",
            "--unshare-user",
            "--die-with-parent",
            "--new-session",
            "--disable-userns",
            "--cap-drop",
            "ALL",
            "--clearenv",
        ]
        environment = {
            "PATH": "/usr/bin:/bin",
            "HOME": "/tmp",
            "LANG": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            **dict(request_env or {}),
        }
        for name, value in environment.items():
            args.extend(("--setenv", name, value))
        args.extend(("--tmpfs", "/tmp", "--proc", "/proc", "--dev", "/dev"))
        for path in _SYSTEM_PATHS:
            if Path(path).exists():
                args.extend(("--ro-bind", path, path))
        workspace = str(self._workspace)
        mount = "--ro-bind" if self._workspace_read_only else "--bind"
        args.extend((mount, workspace, workspace))
        return args

    def _resolve_workspace_path(self, path: str) -> Path:
        value = Path(path)
        resolved = (value if value.is_absolute() else self._workspace / value).resolve()
        if not resolved.is_relative_to(self._workspace):
            raise OSError(f"Path escapes Bubblewrap workspace: {path}")
        return resolved

    async def _filesystem(self, script: str, path: str, *, stdin: bytes | None = None) -> str:
        # Pass file contents through a pipe, never through the host shell or argv.
        process = await asyncio.create_subprocess_exec(
            *self._prefix(None),
            "--chdir",
            self.cwd,
            "--",
            _PYTHON,
            "-I",
            "-c",
            script,
            path,
            stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            async with asyncio.timeout(30):
                stdout, stderr = await process.communicate(stdin)
        except (TimeoutError, asyncio.CancelledError):
            if process.returncode is None:
                process.kill()
            await process.communicate()
            raise
        if process.returncode != 0:
            raise OSError(stderr.decode(errors="replace").strip())
        return stdout.decode("utf-8")


__all__ = ["BubblewrapEnvironment"]
