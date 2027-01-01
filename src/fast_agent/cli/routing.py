"""Select implicit `go` and expand agent shorthand without parsing option values.

Typer owns the option set, aliases, arity, validation and errors. Only the few
forms Typer doesn't express (e.g. --model with no value) are special here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from typer.core import TyperCommand, TyperGroup, TyperOption

from fast_agent.cli.constants import MODEL_PICKER_SENTINEL, RESUME_LATEST_SENTINEL
from fast_agent.cli.prompt_argument_hint import PromptArgumentHintGroup

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator, Mapping

    from typer._click.core import Command, Context

GO_OPTION_DEFAULTS = {
    "--model": MODEL_PICKER_SENTINEL,
    "--models": MODEL_PICKER_SENTINEL,
    "--resume": RESUME_LATEST_SENTINEL,
}


def option_arities(command: Command) -> dict[str, int]:
    return {
        name: 0 if param.is_flag or param.count else param.nargs
        for param in command.params
        if isinstance(param, TyperOption)
        for name in (*param.opts, *param.secondary_opts)
    }


def option_arity(token: str, options: Mapping[str, int]) -> int | None:
    """How many *following* words belong to this option? None means it isn't ours."""
    if token.startswith("--"):
        name, equals, _ = token.partition("=")
        if name not in options:
            return None
        count = options[name]
        return count - 1 if equals and count else count
    if not token.startswith("-") or token == "-":
        return None

    # In a short cluster the first value-taking option owns the rest (-qmhello).
    for index, letter in enumerate(token[1:], start=1):
        count = options.get(f"-{letter}")
        if count is None:
            return None
        if count:
            return count if index == len(token) - 1 else count - 1
    return 0


def root_prefix(args: list[str], options: Mapping[str, int]) -> tuple[int, bool] | None:
    """Return the command boundary and whether the root options alone start a session."""
    index = 0
    start_session = False
    while index < len(args):
        token = args[index]
        count = option_arity(token, options)
        if count is None:
            break
        name = token.partition("=")[0]
        if name == "--version" or index + count >= len(args):
            # Root-only action or missing value. Don't load another command.
            return None
        if name in {"--home", "--workspace", "--agent-profile"}:
            start_session = True
        index += 1 + count
    return index, start_session


def expand_serve_alias(args: list[str]) -> list[str]:
    """Expand --serve[=TRANSPORT] only in the command slot."""
    _, equals, transport = args[0].partition("=")
    rest = args[1:]
    if not equals and rest and not rest[0].startswith("-"):
        transport = rest.pop(0)
    transport = transport.strip()
    if transport in {"", "mcp"}:
        return ["serve", *rest]
    return ["serve", "--transport", transport, *rest]


def option_groups(
    args: list[str], options: Mapping[str, int], *, optional: Collection[str] = ()
) -> Iterator[tuple[str | None, list[str]]]:
    """Keep options with their values, even if a value looks like another option.

    Leave `--`, subcommands and unrecognized input to Typer as an opaque tail.
    """
    index = 0
    while index < len(args):
        token = args[index]
        count = option_arity(token, options)
        if count is None:
            yield None, args[index:]
            return
        name = token.partition("=")[0]
        if token in optional and (index + 1 == len(args) or args[index + 1].startswith("-")):
            count = 0
        end = index + 1 + count
        yield name, args[index:end]
        index = end


def _expand_agent_args(
    command: Command, args: list[str], *, interactive: bool = False
) -> list[str]:
    defaults = GO_OPTION_DEFAULTS if interactive else {}
    expanded: list[str] = []
    for name, words in option_groups(args, option_arities(command), optional=defaults):
        token = words[0]
        if name is None:
            expanded.extend(words)
        elif token == "-xx":
            expanded.extend(["--shell", "--subagents"])
        elif name in defaults and len(words) == 1 and not token.partition("=")[2]:
            expanded.extend([name, defaults[name]])
        elif token.startswith("--image-gen="):
            model = token.partition("=")[2].strip()
            expanded.extend(["--image-gen-model", model] if model else ["--image-gen"])
        elif interactive and token.startswith("--live="):
            mode = token.partition("=")[2].strip()
            expanded.append("--live")
            if mode.casefold() not in {"true", "1", "yes", "on", ""}:
                expanded.extend(["--live-mode", mode])
        else:
            expanded.extend(words)
    return expanded


class GoGroup(PromptArgumentHintGroup):
    def parse_args(self, ctx: Context, args: list[str]) -> list[str]:
        return super().parse_args(ctx, _expand_agent_args(self, args, interactive=True))


class ServeGroup(TyperGroup):
    def parse_args(self, ctx: Context, args: list[str]) -> list[str]:
        return super().parse_args(ctx, _expand_agent_args(self, args))


class ServeCommand(TyperCommand):
    def parse_args(self, ctx: Context, args: list[str]) -> list[str]:
        return super().parse_args(ctx, _expand_agent_args(self, args))
