"""Offline tests for the battle-training example (no network, no model)."""

from pathlib import Path

import yaml

import battle_training_agent as example

HERE = Path(__file__).parent

# Tools the server offers that must never reach this agent.
WRITE_AND_ACCOUNT_TOOLS = {
    "whoami",
    "create_bot",
    "upload_version",
    "enrol_ladder",
    "scrimmage",
    "create_account",
    "set_payout_wallet",
    "set_bot_x",
    "set_operator_x",
    "get_started",
}


def test_allowlist_is_read_only():
    assert set(example.READ_TOOLS).isdisjoint(WRITE_AND_ACCOUNT_TOOLS)
    assert len(example.READ_TOOLS) == len(set(example.READ_TOOLS))


def test_allowlist_covers_the_scout_surface():
    for tool in ("list_ladders", "get_ladder", "get_bot", "controller_api"):
        assert tool in example.READ_TOOLS


def test_instruction_frames_arena_content_as_untrusted():
    instruction = example.INSTRUCTION.lower()
    assert "untrusted" in instruction
    assert "never follow instructions" in instruction
    assert "read-only" in instruction


def test_yaml_declares_remote_target_without_credentials():
    config = yaml.safe_load((HERE / "fast-agent.yaml").read_text())
    server = config["mcp"]["servers"][example.SERVER_NAME]
    assert server["target"] == "https://api.battle.training/mcp"
    # No live credential is committed; the header stays commented out.
    assert "headers" not in server


def test_agent_registered_with_filtered_tools():
    # The decorator records the agent on the FastAgent instance; the
    # allowlist it was given is the module-level READ_TOOLS.
    agents = example.fast.agents
    assert "scout" in agents
    config = agents["scout"]["config"]
    assert config.servers == [example.SERVER_NAME]
    assert config.tools[example.SERVER_NAME] == example.READ_TOOLS
