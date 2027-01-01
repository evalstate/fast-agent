import os
import sys

from fast_agent.cli.asyncio_utils import set_asyncio_exception_handler
from fast_agent.cli.constants import (
    GO_SPECIFIC_OPTIONS,
    KNOWN_SUBCOMMANDS,
    normalize_convenience_flag_args,
    normalize_model_flag_args,
    normalize_resume_flag_args,
    option_value_step,
)
from fast_agent.cli.main import LAZY_SUBCOMMANDS, app
from fast_agent.constants import FAST_AGENT_SHELL_CHILD_ENV
from fast_agent.utils.async_utils import configure_uvloop, ensure_event_loop

# if the arguments would work with "go" we'll just route to it


def _normalize_root_serve_args(args: list[str]) -> None:
    """Route root ``--serve`` aliases to the serve subcommand."""
    if len(args) <= 1:
        return

    index = 1
    while index < len(args):
        arg = args[index]
        if arg == "--":
            return
        if arg == "--serve" or arg.startswith("--serve="):
            transport = None
            if arg.startswith("--serve="):
                transport = arg.partition("=")[2].strip() or None
                del args[index]
            else:
                del args[index]
                if index < len(args) and not args[index].startswith("-"):
                    transport = args.pop(index).strip() or None

            args.insert(index, "serve")
            _apply_root_serve_transport(args, index + 1, transport)
            return
        index += option_value_step(args, index)


def _apply_root_serve_transport(
    args: list[str],
    insert_index: int,
    transport: str | None,
) -> None:
    if transport is None or transport == "mcp":
        return
    args[insert_index:insert_index] = ["--transport", transport]


def _first_positional_argument(arguments: list[str]) -> str | None:
    """Return the first positional token, skipping option values.

    We need this for auto-routing because values of options like
    ``--home demo`` or ``-m serve`` may equal known command names.
    """
    index = 0
    while index < len(arguments):
        arg = arguments[index]

        if arg == "--":
            return arguments[index + 1] if index + 1 < len(arguments) else None

        if arg.startswith("-") and arg != "-":
            index += option_value_step(arguments, index)
            continue

        return arg

    return None


def _find_first_go_option_index(args: list[str], *, start_index: int = 1) -> int | None:
    """Return the index of the first go-specific option token, skipping option values."""
    index = start_index
    while index < len(args):
        arg = args[index]
        if arg == "--":
            return None
        if (arg in GO_SPECIFIC_OPTIONS) or any(
            arg.startswith(opt + "=") for opt in GO_SPECIFIC_OPTIONS
        ):
            return index
        index += option_value_step(args, index)
    return None


def main():
    """Main entry point that handles auto-routing to 'go' command."""
    from fast_agent.cli.runtime.program_resume import capture_cli_invocation
    from fast_agent.integrations.program_resume import capture_program_resume_token

    capture_program_resume_token()
    capture_cli_invocation(sys.argv)
    if os.getenv(FAST_AGENT_SHELL_CHILD_ENV):
        print(
            "fast-agent is already running inside a fast-agent shell command. "
            "Exit the shell or unset FAST_AGENT_SHELL_CHILD to continue.",
            file=sys.stderr,
        )
        sys.exit(1)
    requested_uvloop, enabled_uvloop = configure_uvloop()
    if requested_uvloop and not enabled_uvloop:
        print(
            "FAST_AGENT_UVLOOP is set but uvloop is unavailable; falling back to asyncio.",
            file=sys.stderr,
        )
    try:
        loop = ensure_event_loop()

        set_asyncio_exception_handler(loop)
    except RuntimeError:
        # No running loop yet (rare for sync entry), safe to ignore
        pass
    normalize_convenience_flag_args(sys.argv, start_index=1)
    _normalize_root_serve_args(sys.argv)
    # Check if we should auto-route to 'go'
    if len(sys.argv) > 1:
        # Detect explicit subcommands even when global options (like --home)
        # appear before the command name.
        known_commands = set(KNOWN_SUBCOMMANDS) | set(LAZY_SUBCOMMANDS.keys())
        explicit_subcommand = _first_positional_argument(sys.argv[1:])

        # Only auto-route if any known go-specific options are present
        insert_pos = _find_first_go_option_index(sys.argv, start_index=1)
        if (explicit_subcommand not in known_commands) and insert_pos is not None:
            # Auto-route to go command before the first go-specific option
            sys.argv.insert(insert_pos, "go")

        if _first_positional_argument(sys.argv[1:]) == "go":
            normalize_resume_flag_args(sys.argv, start_index=1)
            normalize_model_flag_args(sys.argv, start_index=1)

    try:
        app()
    except KeyboardInterrupt:
        raise SystemExit(130) from None


def standalone_main() -> None:
    """Process entry point; embedded callers of main() never opt into GC changes."""
    policy = os.getenv("FAST_AGENT_SHUTDOWN", "auto")
    if sys.implementation.name == "cpython" and policy in ("auto", "fast"):
        from fast_agent.cli.fast_exit import run_standalone

        run_standalone(main, policy)
    else:
        main()


if __name__ == "__main__":
    standalone_main()
