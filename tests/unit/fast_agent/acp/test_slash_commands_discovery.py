from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from fast_agent.acp.slash.handlers import cards_manager as packs_slash_handler
from fast_agent.acp.slash.handlers import commands as commands_handler
from fast_agent.acp.slash.handlers import plugins as plugins_slash_handler

if TYPE_CHECKING:
    from collections.abc import Callable


def test_resolve_available_command_name_matches_case_insensitively() -> None:
    assert (
        commands_handler._resolve_available_command_name(
            " STATUS ",
            {"status", "history"},
        )
        == "status"
    )


def test_resolve_available_command_name_rejects_ambiguous_casefold_matches() -> None:
    assert commands_handler._resolve_available_command_name("STATUS", {"Status", "status"}) is None


def test_unknown_command_family_escapes_backticks_in_name() -> None:
    rendered = commands_handler._render_unknown_command_family("skill`s")

    assert "Unknown command family: `` skill`s ``." in rendered


def test_missing_command_metadata_escapes_backticks_in_command() -> None:
    rendered = commands_handler._render_missing_metadata("jump`now", "run`fast")

    assert "No discovery metadata for `` /jump`now run`fast `` yet." in rendered


@pytest.mark.parametrize(
    ("parse", "arguments", "expected"),
    [
        (packs_slash_handler._parse_packs_arguments, "show alpha", ("readme", "alpha")),
        (packs_slash_handler._parse_packs_arguments, "install alpha", ("add", "alpha")),
        (packs_slash_handler._parse_packs_arguments, None, ("list", "")),
        (plugins_slash_handler._parse_plugins_arguments, "install alpha", ("add", "alpha")),
        (plugins_slash_handler._parse_plugins_arguments, "marketplace", ("available", "")),
        (plugins_slash_handler._parse_plugins_arguments, None, ("list", "")),
    ],
    ids=[
        "packs_show_is_readme",
        "packs_install_is_add",
        "packs_default_list",
        "plugins_install_is_add",
        "plugins_marketplace_is_available",
        "plugins_default_list",
    ],
)
def test_parse_manager_arguments_normalizes_aliases(
    parse: Callable[[str | None], tuple[str, str]],
    arguments: str | None,
    expected: tuple[str, str],
) -> None:
    assert parse(arguments) == expected
