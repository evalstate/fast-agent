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
            else:
                args[index : index + 1] = ["--live", "--live-mode", value]
                index += 3
            continue
        index += option_value_step(args, index)


def _normalize_optional_value_flag_args(
    args: list[str],
    option_names: frozenset[str],
    sentinel: str,
    *,
    start_index: int = 0,
) -> None:
    index = start_index
    while index < len(args):
        arg = args[index]
        if arg == "--":
            return
        if arg.endswith("=") and arg[:-1] in option_names:
            args[index] = arg[:-1]
            args.insert(index + 1, sentinel)
            index += 2
            continue
        if arg in option_names:
            next_arg = args[index + 1] if index + 1 < len(args) else None
            if next_arg is None or next_arg.startswith("-"):
                args.insert(index + 1, sentinel)
            index += 2
            continue
        index += option_value_step(args, index)


def normalize_resume_flag_args(args: list[str], *, start_index: int = 0) -> None:
    _normalize_optional_value_flag_args(
        args,
        _RESUME_OPTIONAL_VALUE_OPTIONS,
        RESUME_LATEST_SENTINEL,
        start_index=start_index,
    )


def normalize_model_flag_args(args: list[str], *, start_index: int = 0) -> None:
    _normalize_optional_value_flag_args(
        args,
        _MODEL_OPTIONAL_VALUE_OPTIONS,
        MODEL_PICKER_SENTINEL,
        start_index=start_index,
    )


_RESUME_OPTIONAL_VALUE_OPTIONS = frozenset({"--resume"})
_MODEL_OPTIONAL_VALUE_OPTIONS = frozenset({"--model", "--models"})

# Go-specific options that trigger auto-routing to the 'go' command,
# partitioned into disjoint groups by value arity so routing and
# option-skipping rules cannot drift apart.
_GO_FLAG_OPTIONS = frozenset(
    {
        "--local",
        "--atif2-exclude-tool-errors",
        "--shell",
        "--no-shell",
        "-x",
        "--subagents",
        "--no-subagents",
        "--herdr",
        "--no-herdr",
        "--image-gen",
        "--no-image-gen",
        "--ptc",
        "--no-ptc",
        "--ptc-all",
        "--ptc-search",
        "--a2a-oauth",
        "--no-a2a-oauth",
        "--no-home",
        "--watch",
        "--reload",
        "--live",
    }
)

LONG_OPTIONS_WITH_OPTIONAL_VALUES = _RESUME_OPTIONAL_VALUE_OPTIONS | _MODEL_OPTIONAL_VALUE_OPTIONS

_GO_VALUE_OPTIONS = frozenset(
    {
        "--npx",
        "--uvx",
        "--stdio",
        "--pack",
        "--card-pack",
        "--pack-registry",
        "--url",
        "--mcp-protocol",
        "--base-url",
        "--model-url",
        "--model-api",
        "--model-auth",
        "--model-api-key-env",
        "--model-profile",
        "--agent",
        "--agent-profile",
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
        "--trajectory-format",
        "--servers",
        "--auth",
        "--environment",
        "-E",
        "--client-metadata-url",
        "--name",
        "--config-path",
        "-c",
        "--subagent-model",
        "--herdr-worker-parent",
        "--image-gen-model",
        "--skills",
        "--skills-dir",
        "--agent-cards",
        "--card",
        "--card-tool",
        "--a2a",
        "--a2a-transport",
        "--home",
        "--workspace",
        "--live-mode",
    }
)

# Options that should automatically route to the 'go' command
GO_SPECIFIC_OPTIONS = _GO_FLAG_OPTIONS | LONG_OPTIONS_WITH_OPTIONAL_VALUES | _GO_VALUE_OPTIONS

_EXTRA_LONG_OPTIONS_WITH_VALUES = frozenset(
    {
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

_EXTRA_SHORT_OPTIONS_WITH_VALUES = frozenset({"-t", "-d", "-o"})
_EXTRA_SHORT_OPTIONS_WITHOUT_VALUES = frozenset({"-q", "-v", "-f", "-y", "-s", "-h"})

LONG_OPTIONS_WITH_VALUES = (
    frozenset(option for option in _GO_VALUE_OPTIONS if option.startswith("--"))
    | _EXTRA_LONG_OPTIONS_WITH_VALUES
)

SHORT_OPTIONS_WITH_VALUES = (
    frozenset(
        option
        for option in _GO_VALUE_OPTIONS
        if option.startswith("-") and not option.startswith("--")
    )
    | _EXTRA_SHORT_OPTIONS_WITH_VALUES
)

_SHORT_OPTIONS_WITHOUT_VALUES = (
    frozenset(
        option
        for option in _GO_FLAG_OPTIONS
        if option.startswith("-") and not option.startswith("--")
    )
    | _EXTRA_SHORT_OPTIONS_WITHOUT_VALUES
)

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
