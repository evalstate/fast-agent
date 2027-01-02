"""Explicit, human-approved writes of one MCP shortcut to its configuration file."""

from __future__ import annotations

import io
import os
import stat
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from fast_agent.home import (
    PREFERRED_CONFIG_FILENAME,
    ConfigDiscoveryError,
    find_config_in_directory,
    find_secrets_in_directory,
)
from fast_agent.mcp.server_entry import clean_description, validate_description, validate_server_key

if TYPE_CHECKING:
    from fast_agent.config import MCPServerSettings, MCPSettings, Settings
    from fast_agent.mcp.server_entry import McpEnvBinding

type FileScope = Literal["project", "global"]


def save_paths(settings: Settings) -> dict[FileScope, Path]:
    """Use the same active file and global layer as config discovery, including aliases."""
    from fast_agent.config.loading import resolve_global_plugin_home_path
    from fast_agent.paths import resolve_home_dir

    if settings._fast_agent_no_home:
        return {}

    def in_directory(directory: Path) -> Path:
        return find_config_in_directory(directory) or directory / PREFERRED_CONFIG_FILENAME

    try:
        project = (
            Path(settings._config_file)
            if settings._config_file
            else in_directory(resolve_home_dir(settings))
        )
        home = settings._fast_agent_global_plugin_home
        global_home = (
            Path(home)
            if home
            else resolve_global_plugin_home_path(
                fast_agent_home=os.getenv("FAST_AGENT_HOME"), home=Path.home(), cwd=Path.cwd()
            )
        )
        paths: dict[FileScope, Path] = {"project": project}
        if global_home is not None:
            path = in_directory(global_home)
            if project.resolve() == path.resolve():
                # An explicitly selected global home isn't a separate project file.
                paths.clear()
            paths["global"] = path
        return paths
    except (ConfigDiscoveryError, OSError, RuntimeError) as exc:
        raise ValueError("Cannot resolve the MCP configuration destination.") from exc


def _connection_fields(config: MCPServerSettings) -> dict[str, Any]:
    """Never dump effective settings: they can contain credentials and resolved environment."""
    if config.transport == "http" and config.url:
        fields: dict[str, Any] = {"url": config.url, "preserve_url_path": True}
        if config.disallow_private_networks:
            fields["disallow_private_networks"] = True
    elif config.command in ("npx", "uvx") and config.args:
        fields = {"command": config.command, "args": config.args}
    else:
        raise ValueError("Only HTTP, npx and uvx shortcuts can be saved here.")
    if config.protocol_mode != "auto":
        fields["protocol_mode"] = config.protocol_mode
    return fields


def _mapping(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.setdefault(key, {})
    if (
        not isinstance(value, dict)
        or getattr(value, "merge", None)
        or getattr(getattr(value, "anchor", None), "value", None)
    ):
        raise ValueError("Use a plain YAML mapping for the MCP configuration.")
    return value


def _check_existing(key: str, entry: dict[str, Any], current: MCPServerSettings) -> None:
    """Do not opt in a different command if the file changed since this agent loaded."""
    from fast_agent.config import MCPSettings
    from fast_agent.config.loading import resolve_env_vars

    try:
        disk = MCPSettings.model_validate({"servers": {key: resolve_env_vars(entry)}}).servers[key]
    except (TypeError, ValueError) as exc:
        raise ValueError("Cannot validate the existing MCP entry. Check the file.") from exc
    if any(
        getattr(disk, attr) != getattr(current, attr)
        for attr in (
            "management",
            "url",
            "command",
            "args",
            "cwd",
            "transport",
            "auto_connect",
            "description",
        )
    ):
        raise ValueError("The MCP definition has changed on disk. Reload before saving.")


def write_shortcut(
    path: Path,
    key: str,
    *,
    current: MCPServerSettings | None,
    connection: MCPServerSettings | None,
    binding: McpEnvBinding | None,
    description: str,
    auto_connect: bool,
    defaults: dict[str, Any],
) -> MCPSettings:
    """Commit a single checked entry. No runtime mutation until the atomic write succeeds."""
    import yaml
    from ruamel.yaml import YAML, YAMLError
    from ruamel.yaml.scalarstring import DoubleQuotedScalarString as Quoted

    from fast_agent.config import MCPSettings
    from fast_agent.config.loading import resolve_env_vars
    from fast_agent.session.atomic_io import atomic_write_bytes

    validate_server_key(key)
    description = validate_description(description)
    if "${" in description or (
        connection
        and any("${" in part for part in [connection.url or "", *(connection.args or [])])
    ):
        raise ValueError("Use the HTTP header or Environment field for ${VARIABLE}.")

    codec = YAML(typ="rt")
    codec.preserve_quotes = True
    try:
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError("Choose a regular configuration file, not a symlink.")
        original = path.read_bytes() if path.exists() else None
        text = original.decode("utf-8") if original else ""
        document = codec.load(text)
        preamble = ""
        if document is None:
            # A standalone comment has no YAML node for the round-trip parser to keep.
            preamble = "".join(
                line + "\n" for line in text.splitlines() if line.lstrip().startswith("#")
            )
            document = {}
        if not isinstance(document, dict):
            raise ValueError("Expected a YAML configuration mapping.")
        mcp = _mapping(document, "mcp")
        if "targets" in mcp:
            raise ValueError("Migrate mcp.targets to mcp.servers before saving.")
        servers = _mapping(mcp, "servers")
        if current is None:
            if key in servers:
                raise ValueError("The configuration already contains this server name.")
            entry: dict[str, Any] = {}
            servers[Quoted(key)] = entry
        else:
            if key not in servers:
                raise ValueError("Server not found in this file. Reload before saving.")
            entry = _mapping(servers, key)
            _check_existing(key, entry, current)

        if connection is not None:
            # Do not let a new destination inherit unrelated credentials or other overrides.
            secrets = find_secrets_in_directory(path.parent)
            if secrets:
                overrides = yaml.safe_load(secrets.read_bytes()) or {}
                if key in _mapping(_mapping(overrides, "mcp"), "servers"):
                    raise ValueError(
                        "A secrets file has overrides for this name. Edit YAML instead."
                    )
            if entry.keys() - {
                "target",
                "transport",
                "url",
                "preserve_url_path",
                "disallow_private_networks",
                "command",
                "args",
                "protocol_mode",
                "description",
                "auto_connect",
                "load_on_start",
            }:
                raise ValueError("This target has extra settings. Replace it in YAML instead.")
            for field in tuple(entry):
                if field != "description":
                    del entry[field]
            for field, value in _connection_fields(connection).items():
                if isinstance(value, list):
                    value = [Quoted(arg) for arg in value]
                elif isinstance(value, str):
                    value = Quoted(value)
                entry[field] = value
            if binding:
                # Only the reviewed template, never the effective headers or child environment.
                entry[binding.section] = {Quoted(binding.name): Quoted(binding.template)}

        # A description-only edit must not change startup policy, including omitted
        # settings and explicitly deferred servers.
        if connection is not None or (
            current is not None and auto_connect != (current.auto_connect and current.load_on_start)
        ):
            entry["auto_connect"] = auto_connect
            entry["load_on_start"] = auto_connect

        # Keep placeholders and comments in an existing description if not edited.
        if current is None or description != clean_description(current.description):
            if description:
                entry["description"] = Quoted(description)
            else:
                entry.pop("description", None)

        stream = io.StringIO()
        codec.dump(document, stream)
        written = (preamble + stream.getvalue()).encode("utf-8")
        # Ruamel and the config loader use different YAML dialects. Don't publish
        # a round-trip that changed the meaning of any unrelated setting.
        parsed = yaml.safe_load(written)
        raw = parsed["mcp"]["servers"][key]
        expected = yaml.safe_load(text) or {}
        _mapping(_mapping(expected, "mcp"), "servers")[key] = raw
        if parsed != expected:
            raise ValueError("Saving would change unrelated settings. Edit the YAML file instead.")
        try:
            result = MCPSettings.model_validate(
                {"servers": {key: resolve_env_vars(raw)}, "defaults": defaults}
            )
        except (ValueError, TypeError) as exc:
            raise ValueError("Cannot validate the updated MCP definition.") from exc
        if (path.read_bytes() if path.exists() else None) != original:
            raise ValueError("Configuration changed while saving. Try again.")
        mode = stat.S_IMODE(path.stat().st_mode) if original is not None else 0o600
        atomic_write_bytes(path, written, mode=mode)
        return result
    except (
        ConfigDiscoveryError,
        YAMLError,
        yaml.YAMLError,
        UnicodeError,
        TypeError,
        KeyError,
        AttributeError,
    ) as exc:
        raise ValueError("Cannot safely update this YAML file. Check the configuration.") from exc
    except OSError as exc:
        raise ValueError(f"Could not write {path.name}: {exc.strerror}.") from exc
