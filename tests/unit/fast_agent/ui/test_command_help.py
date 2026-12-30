from __future__ import annotations

from fast_agent.ui.command_payloads import CommandError
from fast_agent.ui.prompt.completer import CompletionEngine
from fast_agent.ui.prompt.parser import parse_special_input


def test_parse_help_status_topic() -> None:
    assert parse_special_input("/help") == "HELP"
    assert parse_special_input("/HELP STATUS") == "HELP:STATUS"

    invalid = parse_special_input("/help unknown")
    assert invalid == CommandError(message="Unexpected arguments for /help: unknown")


def test_help_status_topic_is_completed() -> None:
    completer = CompletionEngine(agents=[])

    completions = list(completer.complete("/help sta"))

    assert [(completion.text, completion.display_meta_text) for completion in completions] == [
        ("status", "Explain the interactive status bar")
    ]
