"""Main CLI entry point for MCP Agent."""

# PEP 810: deferred until first use on Python 3.15+, ignored on earlier versions.
# Keep this to modules whose names are only used inside functions.
__lazy_modules__ = [
    "fast_agent.cli.display",
    "fast_agent.cli.update_check",
    "importlib.metadata",
]

import importlib
import os
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any, NamedTuple

import typer
import typer.main
from typer._click.core import Command, Context
from typer._click.formatting import HelpFormatter
from typer.core import TyperCommand

from fast_agent.cli.command_support import ensure_context_object
from fast_agent.cli.display import print_section_header
from fast_agent.cli.home_helpers import resolve_workspace_and_home_options
from fast_agent.cli.prompt_argument_hint import PromptArgumentHintGroup
from fast_agent.cli.routing import expand_serve_alias, option_arities, option_arity, root_prefix
from fast_agent.cli.shared_options import CommonAgentOptions, apply_agent_profile
from fast_agent.cli.update_check import (
    check_for_update_notice,
    default_plugin_roots,
    should_run_update_check,
)
from fast_agent.constants import FAST_AGENT_SHELL_CHILD_ENV
from fast_agent.ui.console import SurrogateSafeConsole
from fast_agent.ui.console import console as shared_console


class _CommandSpec(NamedTuple):
    help: str
    summary: str | None = None
    module: str | None = None  # Defaults to the command name.
    app: str = "app"


# Welcome, root help and typo suggestions must not load the command modules.
_COMMANDS = {
    "go": _CommandSpec(
        "Run an interactive agent directly from the command line without creating an agent.py file",
        "Start an interactive session",
    ),
    "local": _CommandSpec(
        "Connect directly to a running local llama.cpp server (shorthand for 'go --local')",
        "Connect to a local llama.cpp server",
        module="go",
        app="local_app",
    ),
    "serve": _CommandSpec(
        "Expose fast-agent to clients over MCP (http or stdio), ACP, or A2A, without writing an agent.py file",
        "Expose fast-agent over MCP, ACP or A2A",
    ),
    "acp": _CommandSpec(
        "Start fast-agent as an ACP stdio server (convenience wrapper for 'serve --transport acp').",
        "Start an ACP stdio server",
    ),
    "export": _CommandSpec("Export persisted session traces."),
    "session": _CommandSpec("Maintain persisted sessions."),
    "check": _CommandSpec("Check and diagnose FastAgent configuration", module="check_config"),
    "update": _CommandSpec("Upgrade the fast-agent CLI using uv."),
    "cards": _CommandSpec("Manage card packs (list/add/remove/update/publish)."),
    "plugins": _CommandSpec("Manage command plugins (list/add/remove/update)."),
    "skills": _CommandSpec(
        "Manage skills (list/available/search/add/remove/update). Add supports marketplace "
        "selectors, GitHub URLs, GitHub paths, and local paths.",
        "Manage skills (list/available/search/add/remove/update)",
    ),
    "config": _CommandSpec("Configure fast-agent settings interactively."),
    "model": _CommandSpec("Interactive model reference setup."),
    "auth": _CommandSpec("Inspect and manage provider and MCP credentials."),
    "discover": _CommandSpec(
        "Discover MCP servers, skills, docs, agents, and registries from a URL or ARD search.",
        "Search for MCP servers, skills, docs and agents",
    ),
    "batch": _CommandSpec("Run batch processing jobs."),
    "scaffold": _CommandSpec(
        "Initialize a new FastAgent project with configuration files and example agent.",
        "Create a project with configuration and an example agent",
        module="setup",
    ),
    "quickstart": _CommandSpec("Create fast-agent quickstarts"),
    "bootstrap": _CommandSpec("Create fast-agent quickstarts", module="quickstart"),
    "demo": _CommandSpec("Demo commands for UI features."),
}

_ROOT_HELP_CONTEXT_KEY = "fast_agent_lazy_root_help"


def _installed_package_version(package_name: str) -> str:
    try:
        return package_version(package_name)
    except PackageNotFoundError:
        return "unknown"


# TyperGroup overrides require vendored base types, not standalone Click types.
class LazyGroup(PromptArgumentHintGroup):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._pending = set(_COMMANDS)
        for name, spec in _COMMANDS.items():
            self.add_command(TyperCommand(name=name, help=spec.help))

    def parse_args(self, ctx: Context, args: list[str]) -> list[str]:
        # Only the first token after root options can select a command. Never
        # search the arguments of an explicit command for go/serve switches.
        prefix = root_prefix(args, option_arities(self))
        if prefix is None:
            return super().parse_args(ctx, args)
        index, start_session = prefix
        if index == len(args) and start_session:
            args = [*args, "go"]
        elif index < len(args):
            first = args[index]
            if first == "--serve" or first.startswith("--serve="):
                args = args[:index] + expand_serve_alias(args[index:])
            elif first.startswith("-") and first not in {"-", "--", *ctx.help_option_names}:
                go = self.get_command(ctx, "go")
                if go is not None and option_arity(first, option_arities(go)) is not None:
                    args = [*args[:index], "go", *args[index:]]
        return super().parse_args(ctx, args)

    def get_command(self, ctx: Context, cmd_name: str) -> Command | None:
        if cmd_name in self._pending and not ctx.meta.get(_ROOT_HELP_CONTEXT_KEY):
            spec = _COMMANDS[cmd_name]
            module = importlib.import_module(f"fast_agent.cli.commands.{spec.module or cmd_name}")
            command = typer.main.get_command(getattr(module, spec.app))
            # Reuse the same command for option discovery and invocation.
            command.name = cmd_name
            self.add_command(command)
            self._pending.remove(cmd_name)
        return super().get_command(ctx, cmd_name)

    def format_help(self, ctx: Context, formatter: HelpFormatter) -> None:
        ctx.meta[_ROOT_HELP_CONTEXT_KEY] = True
        try:
            super().format_help(ctx, formatter)
        finally:
            ctx.meta.pop(_ROOT_HELP_CONTEXT_KEY, None)


app = typer.Typer(
    cls=LazyGroup,
    subcommand_metavar="[COMMAND [ARGS]...]",
    help=(
        "Start a session with `fast-agent go`. You can omit `go` when passing run options. "
        "See `fast-agent go --help`."
    ),
    context_settings={"help_option_names": ["-h", "--help"]},
    add_completion=False,
)


def show_welcome(
    update_notice: str | None = None, *, verbose: bool = False, color: bool = True
) -> None:
    """Show the command overview without importing any of the agents."""
    from rich.table import Table

    console = (
        shared_console
        if color
        else SurrogateSafeConsole(color_system=None, stderr=shared_console.stderr)
    )
    header_title = f"fast-agent v{_installed_package_version('fast-agent-mcp')}"
    print_section_header(console, header_title, color="blue")

    table = Table(show_header=True, box=None)
    table.add_column("Command", style="green", header_style="bold bright_white")
    table.add_column("Description", header_style="bold bright_white")
    for name, spec in _COMMANDS.items():
        if name == "bootstrap" and not verbose:
            continue  # Legacy alias for quickstart.
        label = f"[bold]{name}[/bold]" if name in {"go", "serve", "acp", "export"} else name
        table.add_row(label, spec.help if verbose else spec.summary or spec.help)
    console.print(table)
    console.print(
        "Use [cyan]fast-agent go --help[/cyan] for run options. "
        "You can omit [cyan]go[/cyan] with options such as [cyan]-x[/cyan] or [cyan]-m TEXT[/cyan]."
    )

    if update_notice:
        console.print()
        console.print(update_notice)

    console.print(
        "\nVisit [cyan][link=https://fast-agent.ai]fast-agent.ai[/link][/cyan] for more information."
    )


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    verbose: bool = typer.Option(
        False, "--verbose", "-v", help="Show full command descriptions in the overview"
    ),
    quiet: bool = typer.Option(
        False, "--quiet", "-q", help="For go, print plain replies or just the one-shot output"
    ),
    color: bool = typer.Option(
        True, "--color/--no-color", help="Enable/disable color in the command overview"
    ),
    agent_profile: str | None = CommonAgentOptions.agent_profile(),
    version: bool = typer.Option(False, "--version", help="Show version and exit"),
    no_update_check: bool = typer.Option(
        False,
        "--no-update-check",
        help="Skip startup network checks (fast-agent/plugin updates, recommended plugins)",
    ),
    workspace: Path | None = CommonAgentOptions.workspace(),
    home: Path | None = CommonAgentOptions.home(),
) -> None:
    """fast-agent - Build effective agents using Model Context Protocol (MCP).

    Use --help with any command for detailed usage information.
    """
    if os.getenv(FAST_AGENT_SHELL_CHILD_ENV):
        typer.echo(
            "fast-agent is already running inside a fast-agent shell command. "
            "Exit the shell or unset FAST_AGENT_SHELL_CHILD to continue.",
            err=True,
        )
        raise typer.Exit(1)

    apply_agent_profile(ctx, agent_profile)
    context_payload = ensure_context_object(ctx)
    context_payload["no_update_check"] = no_update_check
    context_payload["explicit_home"] = home is not None
    context_payload["original_fast_agent_home"] = os.environ.get("FAST_AGENT_HOME")

    resolved_workspace, resolved_home = resolve_workspace_and_home_options(
        ctx,
        workspace=workspace,
        home=home,
    )
    context_payload["workspace"] = resolved_workspace
    context_payload["home"] = resolved_home

    update_notice: str | None = None
    if (
        not version
        and ctx.invoked_subcommand is None
        and should_run_update_check(
            disabled=no_update_check,
        )
    ):
        update_notice = check_for_update_notice(
            home=resolved_home, plugin_roots=default_plugin_roots(resolved_home)
        )

    # Handle version flag
    if version:
        typer.echo(f"fast-agent-mcp v{_installed_package_version('fast-agent-mcp')}")
        raise typer.Exit()

    # Show welcome message if no command was invoked
    if ctx.invoked_subcommand is None:
        show_welcome(update_notice=update_notice, verbose=verbose, color=color)
