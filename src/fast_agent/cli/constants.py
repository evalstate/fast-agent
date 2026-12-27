"""Shared constants for CLI routing and commands."""

RESUME_LATEST_SENTINEL = "__latest__"
MODEL_PICKER_SENTINEL = "__picker__"


def option_value_step(args: list[str], index: int) -> int:
    """Return the token advance (1 or 2) for ``args[index]`` when skipping option values.

    Required-value options always consume ``args[index + 1]`` in Click/Typer even when
    the value looks like an option (e.g. ``--message --live=off``). Optional-value
    options (``--model``, ``--models``, ``--resume``) consume ``args[index + 1]`` only
    when it does not start with ``-``.
    """
    arg = args[index]
    if arg.startswith("--"):
        if "=" in arg:
            return 1
        if arg in LONG_OPTIONS_WITH_OPTIONAL_VALUES:
            if index + 1 < len(args) and not args[index + 1].startswith("-"):
                return 2
            return 1
        if arg in LONG_OPTIONS_WITH_VALUES:
            return 2
        return 1

    if arg.startswith("-") and arg != "-":
        for pos, ch in enumerate(arg[1:], start=1):
            short_opt = f"-{ch}"
            if short_opt in SHORT_OPTIONS_WITH_VALUES:
                return 2 if pos == len(arg) - 1 else 1
            if short_opt not in _SHORT_OPTIONS_WITHOUT_VALUES:
                return 1
        return 1

    return 1


def normalize_convenience_flag_args(args: list[str], *, start_index: int = 0) -> None:
    """Expand exact convenience flags before command routing and option parsing."""
    index = start_index
    while index < len(args):
        arg = args[index]
        if arg == "--":
            return
        if arg == "-xx":
            args[index : index + 1] = ["--shell", "--subagents"]
            index += 2
            continue
        if arg.startswith("--image-gen="):
            value = arg.split("=", 1)[1].strip()
            if value:
                args[index : index + 1] = ["--image-gen-model", value]
                index += 2
            else:
                args[index] = "--image-gen"
                index += 1
            continue
        if arg.startswith("--live="):
            value = arg.split("=", 1)[1].strip()
            lowered = value.casefold()
            if lowered in ("true", "1", "yes", "on", ""):
                args[index] = "--live"
                index += 1
            elif lowered in ("false", "0", "no", "off"):
                args[index] = "--no-live"
                index += 1
            else:
                args[index : index + 1] = ["--live", "--live-mode", value]
                index += 3
            continue
        index += option_value_step(args, index)


def normalize_resume_flag_args(args: list[str], *, start_index: int = 0) -> None:
    index = start_index
    while index < len(args):
        arg = args[index]
        if arg == "--":
            return
        if arg == "--resume=":
            args[index] = "--resume"
            args.insert(index + 1, RESUME_LATEST_SENTINEL)
            index += 2
            continue
        if arg == "--resume":
            next_arg = args[index + 1] if index + 1 < len(args) else None
            if next_arg is None or next_arg.startswith("-"):
                args.insert(index + 1, RESUME_LATEST_SENTINEL)
            index += 2
            continue
        index += option_value_step(args, index)


def normalize_model_flag_args(args: list[str], *, start_index: int = 0) -> None:
    index = start_index
    while index < len(args):
        arg = args[index]
        if arg == "--":
            return
        if arg in ("--model=", "--models="):
            args[index] = arg[:-1]
            args.insert(index + 1, MODEL_PICKER_SENTINEL)
            index += 2
            continue
        if arg in ("--model", "--models"):
            next_arg = args[index + 1] if index + 1 < len(args) else None
            if next_arg is None or next_arg.startswith("-"):
                args.insert(index + 1, MODEL_PICKER_SENTINEL)
            index += 2
            continue
        index += option_value_step(args, index)


# Options that should automatically route to the 'go' command
GO_SPECIFIC_OPTIONS = {
    "--npx",
    "--uvx",
    "--stdio",
    "--pack",
    "--card-pack",
    "--pack-registry",
    "--url",
    "--mcp-protocol",
    "--model",
    "--local",
    "--model-url",
    "--model-api",
    "--model-auth",
    "--model-api-key-env",
    "--model-profile",
    "--models",
    "--agent",
    "--instruction",
    "-i",
    "--message",
    "-m",
    "--prompt-file",
    "-p",
    "--attach",
    "-a",
    "--json-schema",
    "--schema-model",
    "--structured-tool-policy",
    "--results",
    "--trajectory-output",
    "--atif2-output",
    "--atif2",
    "--atif2-exclude-tool-errors",
    "--trajectory-format",
    "--servers",
    "--auth",
    "--environment",
    "-E",
    "--client-metadata-url",
    "--name",
    "--config-path",
    "-c",
    "--shell",
    "--no-shell",
    "-x",
    "--subagents",
    "--no-subagents",
    "--subagent-model",
    "--herdr",
    "--no-herdr",
    "--herdr-worker-parent",
    "--image-gen",
    "--no-image-gen",
    "--image-gen-model",
    "--ptc",
    "--no-ptc",
    "--ptc-all",
    "--ptc-search",
    "--skills",
    "--skills-dir",
    "--agent-cards",
    "--card",
    "--card-tool",
    "--a2a",
    "--a2a-transport",
    "--a2a-oauth",
    "--no-a2a-oauth",
    "--home",
    "--workspace",
    "--no-home",
    "--watch",
    "--reload",
    "--resume",
    "--live",
    "--no-live",
    "--live-mode",
    "--tui",
}

_OPTIONS_WITHOUT_VALUES = frozenset(
    {
        "--local",
        "--no-home",
        "--isolated",
        "--shell",
        "--no-shell",
        "--subagents",
        "--no-subagents",
        "--herdr",
        "--no-herdr",
        "--image-gen",
        "--no-image-gen",
        "--watch",
        "--reload",
        "--a2a-oauth",
        "--no-a2a-oauth",
        "--ptc",
        "--no-ptc",
        "--ptc-all",
        "--ptc-search",
        "--live",
        "--no-live",
        "--tui",
        "-x",
    }
)

LONG_OPTIONS_WITH_OPTIONAL_VALUES = frozenset(
    {
        "--model",
        "--models",
        "--resume",
    }
)

_EXTRA_LONG_OPTIONS_WITH_VALUES = frozenset(
    {
        "--base-url",
        "--timeout",
        "--transport",
        "--host",
        "--port",
        "--description",
        "--instance-scope",
        "--missing-shell-cwd",
        "--output",
        "--prompt",
        "--input",
    }
)

LONG_OPTIONS_WITH_VALUES = frozenset(
    {
        option
        for option in GO_SPECIFIC_OPTIONS
        if option.startswith("--")
        and option not in _OPTIONS_WITHOUT_VALUES
        and option not in LONG_OPTIONS_WITH_OPTIONAL_VALUES
    }
    | _EXTRA_LONG_OPTIONS_WITH_VALUES
)

SHORT_OPTIONS_WITH_VALUES = frozenset(
    {
        option
        for option in GO_SPECIFIC_OPTIONS
        if option.startswith("-")
        and not option.startswith("--")
        and option not in _OPTIONS_WITHOUT_VALUES
    }
    | {"-t", "-d", "-o"}
)

_SHORT_OPTIONS_WITHOUT_VALUES = frozenset({"-x", "-q", "-v", "-f", "-y", "-s", "-h"})

# Known subcommands that should not trigger auto-routing
KNOWN_SUBCOMMANDS = {
    "go",
    "serve",
    "acp",
    "scaffold",
    "check",
    "cards",
    "plugins",
    "skills",
    "auth",
    "bootstrap",
    "quickstart",
    "--help",
    "-h",
    "--version",
}
