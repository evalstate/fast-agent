"""Check prompt selection from actual slash command input."""

import pytest

from fast_agent.ui.command_payloads import SelectPromptCommand
from fast_agent.ui.prompt.parser import parse_special_input


@pytest.mark.parametrize(
    "line, name, index",
    [
        ("/prompt 3", None, 3),
        ("/prompt my-prompt", "my-prompt", None),
    ],
)
def test_prompt_selection(line, name, index):
    payload = parse_special_input(line)
    assert isinstance(payload, SelectPromptCommand)
    assert (payload.prompt_name, payload.prompt_index) == (name, index)
