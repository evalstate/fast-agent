"""Dedicated entry point for running FastAgent in ACP mode."""

from __future__ import annotations

import sys
from pathlib import Path  # noqa: TC003 - typer resolves Path annotations at runtime
from typing import TYPE_CHECKING, Any

import typer

from fast_agent.acp.terminal_auth import ACP_LOGIN_OPTION, is_acp_wrapper_launch
from fast_agent.cli.commands import serve
from fast_agent.cli.routing import ServeGroup
from fast_agent.cli.runtime.runner import run_request
from fast_agent.cli.shared_options import CommonAgentOptions, McpProtocolOption, apply_agent_profile
from fast_agent.cli.workspace_helpers import resolve_workspace_option

if TYPE_CHECKING:
    from fast_agent.cli.runtime.run_request import AgentRunRequest

app = typer.Typer(
    help="Start fast-agent as an ACP stdio server (convenience wrapper for 'serve --transport acp').",
    cls=ServeGroup,
    subcommand_metavar="",
    context_settings={"help_option_names": ["-h", "--help"]},
    add_completion=False,
)

# Legacy forwarding policy for fast-agent-acp, not the root command registry.
ROOT_SUBCOMMANDS = {
    "go",
    "serve",
    "scaffold",
    "check",
    "auth",
    "bootstrap",
    "quickstart",
}


def _build_run_request(**kwargs: Any) -> AgentRunRequest:
    return serve._build_run_request(
        transport=serve.ServeTransport.ACP,
        instance_scope=serve.InstanceScope.CONNECTION,
        **kwargs,
    )


def _login_for_acp(provider: str) -> None:
    from fast_agent.auth.providers import get_oauth_provider

    if provider != "codex":
        typer.echo("Only Codex terminal authentication is supported.", err=True)
        raise SystemExit(2)
    try:
        get_oauth_provider("codex").login()
    except (KeyboardInterrupt, typer.Abort):
        typer.echo("Codex login cancelled.", err=True)
        raise SystemExit(130) from None
    except Exception:
        typer.echo(
            "Codex login failed. Retry, or run ‘fast-agent auth provider login codex’ in a terminal.",
            err=True,
        )
        raise SystemExit(1) from None
    typer.echo("Codex login complete. Reconnect the editor’s agent to continue.")


@app.callback(invoke_without_command=True, no_args_is_help=False)
def run_acp(
    ctx: typer.Context,
    name: str = typer.Option("fast-agent-acp", "--name", help="Name for the ACP server"),
    instruction: str | None = CommonAgentOptions.instruction(),
    config_path: str | None = CommonAgentOptions.config_path(),
    servers: str | None = CommonAgentOptions.servers(),
    model: str | None = CommonAgentOptions.model(),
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
    host: str = typer.Option(
        "127.0.0.1",
        "--host",
        help="Host address to bind when using HTTP transport",
    ),
    port: int = typer.Option(
        8000,
        "--port",
        help="Port to use when running as a server with HTTP transport",
    ),
    description: str | None = typer.Option(
        None,
        "--description",
        "-d",
        help="Description used for the exposed send tool (use {agent} to reference the agent name)",
    ),
    shell: bool = CommonAgentOptions.shell(),
    no_shell: bool = CommonAgentOptions.no_shell(),
    subagents: bool | None = CommonAgentOptions.subagents(),
    subagent_model: str | None = CommonAgentOptions.subagent_model(),
    image_gen: bool | None = CommonAgentOptions.image_gen(),
    image_gen_model: str | None = CommonAgentOptions.image_gen_model(),
    acp_client_tools: bool | None = typer.Option(
        None,
        "--acp-client-tools/--no-acp-client-tools",
        help=(
            "Opt in to delegating shell and filesystem tools to client-advertised ACP "
            "capabilities (default: use fast-agent native shell, filesystem, and PTC tools)"
        ),
    ),
    prefer_local_shell: bool = typer.Option(
        False,
        "--prefer-local-shell",
        help=(
            "When --acp-client-tools is enabled in ACP shell mode, keep fast-agent's local "
            "shell runtime instead of the ACP client's terminal capability"
        ),
    ),
    no_permissions: bool = CommonAgentOptions.no_permissions(),
    missing_shell_cwd: serve.MissingShellCwdPolicy | None = typer.Option(
        None,
        "--missing-shell-cwd",
        help="Override shell_execution.missing_cwd_policy (ask, create, warn, error)",
    ),
    resume: str | None = typer.Option(
        None,
        "--resume",
        help="Resume the specified session id",
    ),
    reload: bool = CommonAgentOptions.reload(),
    watch: bool = CommonAgentOptions.watch(),
    agent_profile: str | None = CommonAgentOptions.agent_profile(),
    model_profile: str | None = CommonAgentOptions.model_profile(),
    acp_login: str | None = typer.Option(
        None, ACP_LOGIN_OPTION, help="Run Codex terminal login instead of starting ACP."
    ),
) -> None:
    """Run FastAgent with ACP transport defaults."""
    if acp_login is not None:
        # Keep the same cwd as the succeeding ACP launch (e.g. for relative
        # FAST_AGENT_AUTH_FILE); Codex's credential store is not a model profile.
        resolve_workspace_option(ctx, workspace)
        _login_for_acp(acp_login)
        return
    apply_agent_profile(ctx, agent_profile)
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
        workspace=workspace,
        home=home,
        no_home=no_home,
        skills_dir=skills_dir,
        npx=npx,
        uvx=uvx,
        stdio=stdio,
        description=description,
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
        no_permissions=no_permissions,
        resume=resume,
        reload=reload,
        watch=watch,
        missing_shell_cwd=missing_shell_cwd,
        model_profile=model_profile,
    )
    launch = is_acp_wrapper_launch.set(True)
    try:
        run_request(request)
    finally:
        is_acp_wrapper_launch.reset(launch)


def main() -> None:
    """Console script entrypoint for `fast-agent-acp`."""
    from typer._click.exceptions import ClickException, UsageError

    args = sys.argv[1:]
    if args and args[0] in ROOT_SUBCOMMANDS:
        from fast_agent.cli.__main__ import main as root_cli_main

        root_cli_main()
        return
    try:
        app(standalone_mode=False)
    except typer.TyperException as exc:
        try:
            import typer.rich_utils as rich_utils

            if isinstance(exc, ClickException):
                rich_utils.rich_format_error(exc)
            else:
                typer.echo(f"Error: {exc.format_message()}", err=True)
        except Exception:
            typer.echo(f"Error: {exc.format_message()}", err=True)
        sys.exit(1 if isinstance(exc, UsageError) else exc.exit_code)
