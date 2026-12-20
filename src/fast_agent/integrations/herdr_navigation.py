"""Navigate a running Herdr window only on an explicit user request."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from pathlib import Path, PureWindowsPath
from typing import Any

from fast_agent.integrations.hc_children import (
    _hc_subprocess_env,
    hc_environment,
    read_hc_core_id,
)
from fast_agent.integrations.herdr_ancestry import window_anchor
from fast_agent.integrations.herdr_terminals import HerdrTerminal, list_herdr_terminals

_TIMEOUT_SECONDS = 4
_MAX_OUTPUT = 1024 * 1024


async def _output(*argv: str, env: dict[str, str] | None = None) -> bytes:
    proc = await asyncio.create_subprocess_exec(
        *argv,
        env=env,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        assert proc.stdout is not None
        data = bytearray()
        while chunk := await proc.stdout.read(65536):
            data.extend(chunk)
            if len(data) > _MAX_OUTPUT:
                raise ValueError("Oversized reply")
        if await proc.wait():
            raise ValueError("Command failed")
        return bytes(data)
    finally:
        if proc.returncode is None:
            proc.kill()
            async with asyncio.timeout(1):
                await proc.communicate()


async def _find_app() -> str | None:
    if override := os.environ.get("FAST_AGENT_HERDR_APP", "").strip():
        return override
    executable = await asyncio.to_thread(
        lambda: shutil.which("herdr-app") or shutil.which("herdr-app.exe")
    )
    if executable:
        return executable

    # WSL may not inherit Windows PATH or LOCALAPPDATA. Ask only the current
    # Windows user's registry, without invoking a shell or scanning profiles.
    if not await asyncio.to_thread(Path("/proc/sys/fs/binfmt_misc/WSLInterop").exists):
        return None
    folders = await _output(
        "/mnt/c/Windows/System32/reg.exe",
        "query",
        r"HKCU\Software\Microsoft\Windows\CurrentVersion\Explorer\Shell Folders",
        "/v",
        "Local AppData",
    )
    local = PureWindowsPath(folders.decode().partition("REG_SZ")[2].strip())
    if not local.is_absolute() or len(local.drive) != 2:
        return None
    app = local / "Programs" / "herdr-app" / "herdr-app.exe"
    path = (await _output("/usr/bin/wslpath", "-u", str(app))).decode().strip()
    return await asyncio.to_thread(lambda: shutil.which(path)) if path.startswith("/") else None


async def _request(*argv: str, env: dict[str, str] | None = None) -> dict[str, Any]:
    reply = json.loads(await _output(*argv, env=env))
    if not isinstance(reply, dict) or "error" in reply:
        raise ValueError("Herdr request failed")
    return reply


def _connected_machines(reply: dict[str, Any]) -> dict[str, str]:
    return {
        row["name"]: row["id"]
        for row in reply["machines"]
        if row["state"] == "connected" and row["id"] and row["name"]
    }


async def _viewer_aliases(viewer: str, hc: str, env: dict[str, str]) -> dict[str, str]:
    """Map caller machine names to viewer machine names by core ID (bare = local)."""
    core_id = await asyncio.to_thread(read_hc_core_id)
    if not core_id:
        raise ValueError("Missing local core identity")
    remote = (hc, "exec", "--on", viewer, "--", "hc")
    peers = _connected_machines(await _request(*remote, "machine", "ls", "--json", env=env))
    aliases = {identity: name for name, identity in peers.items()}
    result = {"": aliases[core_id], viewer: ""}
    local = _connected_machines(await _request(hc, "machine", "ls", "--json", env=env))
    for name, identity in local.items():
        if name != viewer and identity in aliases:
            result[name] = aliases[identity]
    return result


def _qualify(identifier: str, machine: str) -> str:
    return f"{machine}/{identifier}" if machine else identifier


def _window_panes(window: dict[str, Any]) -> dict[str, tuple[str, str]]:
    panes: dict[str, tuple[str, str]] = {}
    for space in window["spaces"]:
        space_id = space["id"]
        if not isinstance(space_id, str):
            space_id = ""
        for tab in space["tabs"]:
            tab_id = tab["id"]
            if not isinstance(tab_id, str):
                tab_id = ""
            for row in tab["terminals"]:
                terminal = row["terminal"]
                if not isinstance(terminal, str) or not terminal:
                    raise ValueError("Invalid terminal")
                pane = row.get("pane")
                if isinstance(pane, str) and pane:
                    location = (space_id, tab_id)
                    if terminal in panes and panes[terminal] != location:
                        raise ValueError("Duplicate terminal")
                    panes[terminal] = location
    return panes


def _labels_match(record: HerdrTerminal, window_address: str, location: tuple[str, str]) -> bool:
    # Adopted panes have a space label but the app creates their tab itself.
    machine = window_address.rpartition("/")[0]
    space, tab = location
    return (
        bool(record.space_id)
        and _qualify(record.space_id, machine) == space
        and (not record.tab_id or _qualify(record.tab_id, machine) == tab)
    )


def _verified_target(
    source: str,
    target: str,
    terminals: tuple[HerdrTerminal, ...],
    panes: dict[str, tuple[str, str]],
    aliases: dict[str, str] | None,
) -> str | None:
    """Verify the caller's enclosing pane and the target core in the running app."""
    owners: set[str] = set()
    verified: set[str] = set()
    viewer_target = None
    for record in terminals:
        machine, _, terminal = record.address.rpartition("/")
        if aliases is not None and machine not in aliases:
            continue
        address = _qualify(terminal, aliases[machine] if aliases is not None else machine)
        if record.address == target:
            viewer_target = address
        if address in panes:
            owners.add(record.address)
            if _labels_match(record, address, panes[address]):
                verified.add(record.address)

    anchor = window_anchor(source, terminals, owners)
    if anchor is None or anchor.address not in verified:
        return None
    if target in owners:
        return viewer_target if target in verified else None
    # The running app may be attached to a different core than the viewer's
    # hc CLI. A hidden worker's bare ID is only safe after verifying its core
    # through another visible pane, not just the caller's mirrored pane.
    machine = target.rpartition("/")[0]
    if any(owner.rpartition("/")[0] == machine for owner in verified):
        return viewer_target
    return None


async def navigate_herdr_terminal(address: str, *, peek: bool) -> str | None:
    """Navigate to an exact address from the live listing, or return a toast."""
    source = os.environ.get("HC_TERMINAL_ID", "").strip()
    if not source:
        return "Not running in a Herdr terminal."

    failure = "Herdr app unavailable."
    try:
        async with asyncio.timeout(_TIMEOUT_SECONDS):
            env = None
            if viewer := os.environ.get("FAST_AGENT_HERDR_APP_MACHINE", "").strip():
                failure = "Could not match terminals on the configured Herdr viewer."
                context = hc_environment()
                if context is None or viewer.startswith("-"):
                    return failure
                env = _hc_subprocess_env(context, strip_caller=True)
                aliases = await _viewer_aliases(viewer, context.executable, env)
                command = (context.executable, "exec", "--on", viewer, "--", "herdr-app")
            else:
                app = await _find_app()
                if not app:
                    return failure
                aliases = None
                command = (app,)
            failure = "Could not inspect the Herdr window."
            panes = _window_panes(await _request(*command, "ls", env=env))
            terminals = await list_herdr_terminals(include_self=True)
            if terminals is None:
                return "Could not verify live Herdr terminals."

            viewer_target = _verified_target(source, address, terminals, panes, aliases)
            if viewer_target is None:
                return "Could not verify this terminal in the Herdr window."

            # Hidden workers can be absent from ls. Peek checks the exact
            # address against the window's live terminals without adding a pane.
            action = "pane.focus" if not peek and viewer_target in panes else "terminal.peek"
            failure = "Could not open the Herdr terminal."
            reply = await _request(*command, "do", action, "--terminal", viewer_target, env=env)
            if reply.get("ok") is not True:
                return failure
    except TimeoutError:
        return "Herdr navigation timed out."
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return failure
    return None
