"""Expose fast-agent over MCP (http/stdio) or ACP from the command line."""

from __future__ import annotations

import os
from enum import Enum
from ipaddress import ip_address
from pathlib import Path  # noqa: TC003 - typer resolves Path annotations at runtime
from typing import TYPE_CHECKING

import typer

from fast_agent.cli.home_helpers import resolve_workspace_and_home_options
from fast_agent.cli.runtime.request_builders import build_command_run_request
from fast_agent.cli.runtime.runner import run_request
from fast_agent.cli.shared_options import (
    CommonAgentOptions,
    McpProtocolOption,
    fold_model_profile_into_spec,
    validate_model_profile_option,
)
from fast_agent.mcp.server.common import normalize_serve_oauth_provider
from fast_agent.ui.console import SurrogateSafeConsole

if TYPE_CHECKING:
    from fast_agent.cli.runtime.run_request import AgentRunRequest


class ServeTransport(str, Enum):
    HTTP = "http"
    STDIO = "stdio"
    ACP = "acp"
    A2A = "a2a"


class InstanceScope(str, Enum):
    SHARED = "shared"
    CONNECTION = "connection"
    REQUEST = "request"


class MissingShellCwdPolicy(str, Enum):
    ASK = "ask"
    CREATE = "create"
    WARN = "warn"
    ERROR = "error"


_WARNING_CONSOLE = SurrogateSafeConsole(stderr=True)
DEFAULT_HTTP_HOST = "127.0.0.1"


def _validate_acp_instance_scope(instance_scope: InstanceScope) -> InstanceScope:
    if instance_scope != InstanceScope.CONNECTION:
        raise typer.BadParameter(
            "ACP is always connection-scoped. Remove --instance-scope or set it to connection.",
            param_hint="--instance-scope",
        )
    return InstanceScope.CONNECTION


def _resolve_instance_scope(
    ctx: typer.Context,
    *,
    transport: ServeTransport,
    instance_scope: InstanceScope,
) -> InstanceScope:
    """Apply transport-specific defaults without overriding explicit flags."""
    parameter_source = ctx.get_parameter_source("instance_scope")
    if transport == ServeTransport.ACP and (
        parameter_source is None or parameter_source.name == "DEFAULT"
    ):
        return InstanceScope.CONNECTION
    if transport == ServeTransport.ACP:
        return _validate_acp_instance_scope(instance_scope)
    return instance_scope


def _serves_remote_clients(transport: ServeTransport, host: str) -> bool:
    if transport not in (ServeTransport.HTTP, ServeTransport.A2A):
        return False
    normalized_host = host.strip().lower()
    if normalized_host == "localhost":
        return False
    try:
        return not ip_address(normalized_host).is_loopback
    except ValueError:
        return True


def _serve_security_warning_messages(
    *,
    transport: ServeTransport,
    host: str,
    shell: bool,
) -> list[str]:
    messages: list[str] = []
    serves_remote_clients = _serves_remote_clients(transport, host)
    if serves_remote_clients:
        messages.append(
            "[yellow]Warning:[/yellow] serving on "
            f"[bold]{host}[/bold] exposes fast-agent to remote network clients."
        )
    if shell:
        shell_message = (
            "[bold red]Warning: --shell is enabled; the shell execution tool is available"
        )
        if serves_remote_clients:
            shell_message = f"{shell_message} to remote callers"
        messages.append(f"{shell_message}.[/bold red]")
    return messages


def _emit_serve_security_warnings(
    *,
    transport: ServeTransport,
    host: str,
    shell: bool,
) -> None:
    for message in _serve_security_warning_messages(transport=transport, host=host, shell=shell):
        _WARNING_CONSOLE.print(message)


def _serve_authentication_configured() -> bool:
    """True when the serve command enforces token authentication for remote clients."""
    return normalize_serve_oauth_provider(os.environ.get("FAST_AGENT_SERVE_OAUTH")) == "huggingface"


def _remote_shell_refusal_message(
    *,
    transport: ServeTransport,
    host: str,
    shell: bool,
    allow_remote_shell: bool,
) -> str | None:
    """Refuse to expose the shell tool to remote clients that are not authenticated."""
    if not shell or allow_remote_shell:
        return None
    if not _serves_remote_clients(transport, host):
        return None
    if _serve_authentication_configured():
        return None
    return (
        "--shell exposes the shell execution tool to remote callers, but no "
        "authentication provider is configured. Set FAST_AGENT_SERVE_OAUTH=huggingface "
        "to require bearer tokens, bind a loopback --host, or pass --allow-remote-shell "
        "to accept the exposure."
    )


def _refuse_remote_shell(
    *,
    transport: ServeTransport,
    host: str,
    shell: bool,
    allow_remote_shell: bool,
) -> None:
    message = _remote_shell_refusal_message(
        transport=transport,
        host=host,
        shell=shell,
        allow_remote_shell=allow_remote_shell,
    )
    if message is not None:
        raise typer.BadParameter(message, param_hint="--shell")


def _build_run_request(
    *,
    ctx: typer.Context,
    name: str,
    instruction: str | None,
    config_path: str | None,
    servers: str | None,
    agent_cards: list[str] | None,
    card_tools: list[str] | None,
    urls: list[str] | None,
    auth: str | None,
    client_metadata_url: str | None,
    mcp_protocol: McpProtocolOption | None = None,
    model: str | None,
    skills_dir: Path | None,
    home: Path | None,
    no_home: bool,
    npx: str | None,
    uvx: str | None,
    stdio: str | None,
    transport: ServeTransport,
    host: str,
    port: int,
    shell: bool,
    instance_scope: InstanceScope,
    no_permissions: bool,
    reload: bool,
    watch: bool,
    resume: str | None = None,
    description: str | None = None,
    prefer_local_shell: bool = False,
    acp_client_tools: bool | None = None,
    missing_shell_cwd: MissingShellCwdPolicy | None = None,
    no_shell: bool = False,
    workspace: Path | None = None,
    subagents: bool | None = None,
    subagent_model: str | None = None,
    image_gen: bool | None = None,
    image_gen_model: str | None = None,
    model_profile: str | None = None,
) -> AgentRunRequest:
    validated_profile = validate_model_profile_option(
        model_profile,
        model=model,
        resume=resume,
        require_target_hint="Requires --model.",
    )
    if validated_profile is not None and model is not None:
        model = fold_model_profile_into_spec(model, validated_profile)
    if watch and transport in (ServeTransport.HTTP, ServeTransport.STDIO):
        raise typer.BadParameter(
            "--watch is not supported for MCP serving; restart the server after card changes.",
            param_hint="--watch",
        )
    resolved_workspace, resolved_home = resolve_workspace_and_home_options(
        ctx,
        workspace=workspace,
        home=home,
        no_home=no_home,
    )
    return build_command_run_request(
        name=name,
        instruction_option=instruction,
        config_path=config_path,
        servers=servers,
        urls=urls,
        auth=auth,
        client_metadata_url=client_metadata_url,
        mcp_protocol=mcp_protocol.value if mcp_protocol is not None else None,
        agent_cards=agent_cards,
        card_tools=card_tools,
        model=model,
        message=None,
        prompt_file=None,
        result_file=None,
        resume=resume,
        npx=npx,
        uvx=uvx,
        stdio=stdio,
        target_agent_name=None,
        skills_directory=skills_dir,
        home=resolved_home,
        workspace=resolved_workspace,
        no_home=no_home,
        shell_enabled=shell,
        no_shell=no_shell,
        subagents=subagents,
        subagent_model=subagent_model,
        image_gen=image_gen,
        image_gen_model=image_gen_model,
        prefer_local_shell=prefer_local_shell,
        acp_client_tools=acp_client_tools,
        mode="serve",
        transport=transport.value,
        host=host,
        port=port,
        tool_description=description,
        tool_name_template=None,
        instance_scope=instance_scope.value,
        permissions_enabled=not no_permissions,
        reload=reload,
        watch=watch,
        missing_shell_cwd_policy=missing_shell_cwd.value if missing_shell_cwd else None,
    )


app = typer.Typer(
    help=(
        "Expose fast-agent to clients over MCP (http or stdio), ACP, or A2A, "
        "without writing an agent.py file"
    ),
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    add_completion=False,
)


@app.callback(invoke_without_command=True, no_args_is_help=False)
def serve(
    ctx: typer.Context,
    model_profile: str | None = CommonAgentOptions.model_profile(),
    name: str = typer.Option("fast-agent", "--name", help="Name for the MCP server"),
    instruction: str | None = CommonAgentOptions.instruction(),
    config_path: str | None = CommonAgentOptions.config_path(),
    model: str | None = CommonAgentOptions.model(),
    servers: str | None = CommonAgentOptions.servers(),
    agent_cards: list[str] | None = CommonAgentOptions.agent_cards(),
    card_tools: list[str] | None = CommonAgentOptions.card_tools(),
    urls: list[str] | None = CommonAgentOptions.urls(),
    auth: str | None = CommonAgentOptions.auth(),
    client_metadata_url: str | None = CommonAgentOptions.client_metadata_url(),
    mcp_protocol: McpProtocolOption | None = CommonAgentOptions.mcp_protocol(),
    workspace: Path | None = CommonAgentOptions.workspace(),
    home: Path | None = CommonAgentOptions.home(),
    no_home: bool = CommonAgentOptions.no_home(),
    skills_dir: Path | None = CommonAgentOptions.skills_dir(),
    npx: str | None = CommonAgentOptions.npx(),
    uvx: str | None = CommonAgentOptions.uvx(),
    stdio: str | None = CommonAgentOptions.stdio(),
    transport: ServeTransport = typer.Option(
        ServeTransport.HTTP,
        "--transport",
        help="Transport protocol to expose (http, stdio, acp, a2a)",
    ),
    host: str = typer.Option(
        DEFAULT_HTTP_HOST,
        "--host",
        help="Host address to bind when using HTTP transport",
    ),
    port: int = typer.Option(
        8000,
        "--port",
        help="Port to use when running as a server with HTTP transport",
    ),
    shell: bool = CommonAgentOptions.shell(),
    no_shell: bool = CommonAgentOptions.no_shell(),
    allow_remote_shell: bool = typer.Option(
        False,
        "--allow-remote-shell",
        help=(
            "Allow --shell when serving HTTP or A2A to remote clients without an "
            "authentication provider. Anyone who can reach the endpoint can then run "
            "shell commands as the server process."
        ),
    ),
    subagents: bool | None = CommonAgentOptions.subagents(),
    subagent_model: str | None = CommonAgentOptions.subagent_model(),
    image_gen: bool | None = CommonAgentOptions.image_gen(),
    image_gen_model: str | None = CommonAgentOptions.image_gen_model(),
    acp_client_tools: bool | None = typer.Option(
        None,
        "--acp-client-tools/--no-acp-client-tools",
        help=(
            "When serving ACP, opt in to delegating shell and filesystem tools to "
            "client-advertised ACP capabilities (default: use fast-agent native tools)"
        ),
    ),
    prefer_local_shell: bool = typer.Option(
        False,
        "--prefer-local-shell",
        help=(
            "When serving ACP with --acp-client-tools in shell mode, keep fast-agent's "
            "local shell runtime instead of the ACP client's terminal capability"
        ),
    ),
    instance_scope: InstanceScope = typer.Option(
        InstanceScope.SHARED,
        "--instance-scope",
        help="Control how clients receive isolated agent instances. ACP is always connection-scoped.",
    ),
    no_permissions: bool = typer.Option(
        False,
        "--no-permissions",
        help="Disable tool permission requests (allow all tool executions without asking) - ACP only",
    ),
    missing_shell_cwd: MissingShellCwdPolicy | None = typer.Option(
        None,
        "--missing-shell-cwd",
        help="Override shell_execution.missing_cwd_policy (ask, create, warn, error)",
    ),
    reload: bool = CommonAgentOptions.reload(),
    watch: bool = CommonAgentOptions.watch(),
) -> None:
    """Expose fast-agent to clients over MCP (http/stdio), ACP, or A2A."""
    if ctx.invoked_subcommand is not None:
        return
    _refuse_remote_shell(
        transport=transport,
        host=host,
        shell=shell,
        allow_remote_shell=allow_remote_shell,
    )
    request = _build_run_request(
        ctx=ctx,
        name=name,
        instruction=instruction,
        config_path=config_path,
        servers=servers,
        agent_cards=agent_cards,
        card_tools=card_tools,
        urls=urls,
        auth=auth,
        client_metadata_url=client_metadata_url,
        mcp_protocol=mcp_protocol,
        model=model,
        skills_dir=skills_dir,
        workspace=workspace,
        home=home,
        no_home=no_home,
        npx=npx,
        uvx=uvx,
        stdio=stdio,
        transport=transport,
        host=host,
        port=port,
        shell=shell,
        no_shell=no_shell,
        subagents=subagents,
        subagent_model=subagent_model,
        image_gen=image_gen,
        image_gen_model=image_gen_model,
        prefer_local_shell=prefer_local_shell,
        acp_client_tools=acp_client_tools,
        instance_scope=_resolve_instance_scope(
            ctx,
            transport=transport,
            instance_scope=instance_scope,
        ),
        no_permissions=no_permissions,
        reload=reload,
        watch=watch,
        missing_shell_cwd=missing_shell_cwd,
        model_profile=model_profile,
    )
    _emit_serve_security_warnings(transport=transport, host=host, shell=shell)
    run_request(request)


@app.command("a2a")
def serve_a2a(
    ctx: typer.Context,
    name: str = typer.Option("fast-agent-a2a", "--name", help="Name for the A2A server"),
    instruction: str | None = CommonAgentOptions.instruction(),
    config_path: str | None = CommonAgentOptions.config_path(),
    model: str | None = CommonAgentOptions.model(),
    servers: str | None = CommonAgentOptions.servers(),
    agent_cards: list[str] | None = CommonAgentOptions.agent_cards(),
    card_tools: list[str] | None = CommonAgentOptions.card_tools(),
    urls: list[str] | None = CommonAgentOptions.urls(),
    auth: str | None = CommonAgentOptions.auth(),
    client_metadata_url: str | None = CommonAgentOptions.client_metadata_url(),
    mcp_protocol: McpProtocolOption | None = CommonAgentOptions.mcp_protocol(),
    workspace: Path | None = CommonAgentOptions.workspace(),
    home: Path | None = CommonAgentOptions.home(),
    no_home: bool = CommonAgentOptions.no_home(),
    skills_dir: Path | None = CommonAgentOptions.skills_dir(),
    npx: str | None = CommonAgentOptions.npx(),
    uvx: str | None = CommonAgentOptions.uvx(),
    host: str = typer.Option(
        DEFAULT_HTTP_HOST,
        "--host",
        help="Host address to bind for the A2A HTTP server",
    ),
    port: int = typer.Option(
        8000,
        "--port",
        help="Port to use for the A2A HTTP server",
    ),
    shell: bool = CommonAgentOptions.shell(),
    no_shell: bool = CommonAgentOptions.no_shell(),
    allow_remote_shell: bool = typer.Option(
        False,
        "--allow-remote-shell",
        help=(
            "Allow --shell when serving A2A to remote clients without an "
            "authentication provider. Anyone who can reach the endpoint can then run "
            "shell commands as the server process."
        ),
    ),
    subagents: bool | None = CommonAgentOptions.subagents(),
    subagent_model: str | None = CommonAgentOptions.subagent_model(),
    image_gen: bool | None = CommonAgentOptions.image_gen(),
    image_gen_model: str | None = CommonAgentOptions.image_gen_model(),
    instance_scope: InstanceScope = typer.Option(
        InstanceScope.SHARED,
        "--instance-scope",
        help="Control how A2A clients receive isolated agent instances.",
    ),
    reload: bool = CommonAgentOptions.reload(),
    watch: bool = CommonAgentOptions.watch(),
    model_profile: str | None = CommonAgentOptions.model_profile(),
) -> None:
    """Expose fast-agent over A2A HTTP transports."""
    _refuse_remote_shell(
        transport=ServeTransport.A2A,
        host=host,
        shell=shell,
        allow_remote_shell=allow_remote_shell,
    )
    request = _build_run_request(
        ctx=ctx,
        name=name,
        instruction=instruction,
        config_path=config_path,
        servers=servers,
        agent_cards=agent_cards,
        card_tools=card_tools,
        urls=urls,
        auth=auth,
        client_metadata_url=client_metadata_url,
        mcp_protocol=mcp_protocol,
        model=model,
        skills_dir=skills_dir,
        workspace=workspace,
        home=home,
        no_home=no_home,
        npx=npx,
        uvx=uvx,
        stdio=None,
        transport=ServeTransport.A2A,
        host=host,
        port=port,
        shell=shell,
        no_shell=no_shell,
        subagents=subagents,
        subagent_model=subagent_model,
        image_gen=image_gen,
        image_gen_model=image_gen_model,
        instance_scope=instance_scope,
        no_permissions=False,
        reload=reload,
        watch=watch,
        model_profile=model_profile,
    )
    _emit_serve_security_warnings(transport=ServeTransport.A2A, host=host, shell=shell)
    run_request(request)
