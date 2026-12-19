"""Offline unit tests for the battle.training example helpers.

These tests cover prompt construction and input validation only; they do
not connect to the arena or require fast-agent to be installed.
"""

import unittest
from pathlib import Path

from battle_training import (
    build_compete_prompt,
    build_tour_prompt,
    parse_args,
    validate_name,
)

HERE = Path(__file__).parent


class TourPromptTests(unittest.TestCase):
    def test_tour_is_read_only(self) -> None:
        prompt = build_tour_prompt()
        for tool in ("get_started", "get_rules", "get_ladder", "get_live"):
            self.assertIn(tool, prompt)
        self.assertIn("Do not call any write tool", prompt)
        self.assertIn("not an official model benchmark", prompt)


class CompetePromptTests(unittest.TestCase):
    def test_compete_creates_account_without_key(self) -> None:
        prompt = build_compete_prompt("my-handle", "my-bot")
        self.assertIn("create_account", prompt)
        self.assertIn("Never repeat the key", prompt)
        self.assertIn("https://battle.training/bots/my-bot", prompt)
        self.assertIn("Do not enrol", prompt)

    def test_compete_reuses_existing_key(self) -> None:
        prompt = build_compete_prompt("my-handle", "my-bot", has_key=True)
        self.assertIn("whoami", prompt)
        self.assertNotIn("create_account with handle", prompt)

    def test_compete_enrol_opt_in(self) -> None:
        prompt = build_compete_prompt("my-handle", "my-bot", enrol=True)
        self.assertIn("enrol_ladder", prompt)

    def test_invalid_names_rejected(self) -> None:
        for bad in ("", "A", "-bot", "bot_name", "bot name", "x" * 32):
            with self.assertRaises(ValueError):
                validate_name("bot", bad)

    def test_invalid_theater_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_compete_prompt("my-handle", "my-bot", theater="moon")


class CliAndConfigTests(unittest.TestCase):
    def test_compete_requires_handle_and_bot(self) -> None:
        with self.assertRaises(SystemExit):
            parse_args(["--compete"])

    def test_config_points_at_hosted_mcp_server(self) -> None:
        config = (HERE / "fast-agent.yaml").read_text(encoding="utf-8")
        self.assertIn("https://api.battle.training/mcp", config)
        self.assertIn("battle_training:", config)


if __name__ == "__main__":
    unittest.main()
