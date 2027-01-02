"""Tests for HashAgentCommand (# command) functionality."""

import pytest

from fast_agent.ui.command_payloads import HashAgentCommand
from fast_agent.ui.prompt.completer import CompletionEngine
from fast_agent.ui.prompt.parser import parse_special_input


class TestParseHashAgentCommand:
    """Tests for parsing #agent message syntax."""

    def test_parse_hash_agent_preserves_message_spaces(self):
        """Test that spaces in the message are preserved."""
        result = parse_special_input("#agent this is a   long   message")
        assert isinstance(result, HashAgentCommand)
        assert result.message == "this is a   long   message"
        assert result.quiet is False

    def test_parse_hash_with_space_after_prefix_is_plain_text(self):
        """Headings and spaced hashes should stay as text."""
        result = parse_special_input("#  agent_name  message")
        assert result == "#  agent_name  message"

    def test_parse_hash_only_returns_plain_text(self):
        """Test that # alone returns original text."""
        result = parse_special_input("#")
        # Just "#" returns original text since there's no agent name
        assert result == "#"

    def test_parse_quiet_hash_only_returns_plain_text(self):
        """Test that ## alone remains plain text."""
        result = parse_special_input("##")
        assert result == "##"

    def test_parse_quiet_hash_with_space_returns_plain_text(self):
        """Test that ## message remains plain text until implicit targeting exists."""
        result = parse_special_input("## heading")
        assert result == "## heading"

    def test_parse_heading_returns_plain_text(self):
        result = parse_special_input("# Heading")
        assert result == "# Heading"

    def test_parse_multiline_heading_returns_plain_text(self):
        result = parse_special_input("# heading\nmore")
        assert result == "# heading\nmore"

    @pytest.mark.parametrize(
        "heading",
        [
            "### 2. Use",
            "###heading",
            "#### Notes",
        ],
    )
    def test_parse_heading_with_three_or_more_hashes_returns_plain_text(self, heading: str):
        assert parse_special_input(heading) == heading

    def test_parse_hash_agent_multiline_message(self):
        """Test parsing with newlines in message."""
        result = parse_special_input("#agent line1\nline2")
        assert isinstance(result, HashAgentCommand)
        assert result.agent_name == "agent"
        assert "line1\nline2" in result.message
        assert result.quiet is False


class TestHashCompletionEngine:
    """Tests for # command completion."""

    def test_hash_completer_shows_agents(self):
        """Test that # prefix shows agent completions."""
        completer = CompletionEngine(agents=["test_agent", "other_agent"])

        doc = "#te"
        completions = list(completer.complete(doc))
        texts = [c.text for c in completions]

        assert len(completions) == 1
        # Should include space after agent name for message input
        assert "test_agent " in texts

    def test_hash_completer_shows_all_matching_agents(self):
        """Test that all matching agents are shown."""
        completer = CompletionEngine(agents=["agent_one", "agent_two", "other"])

        doc = "#agent"
        completions = list(completer.complete(doc))
        texts = [c.text for c in completions]

        assert len(completions) == 2
        assert "agent_one " in texts
        assert "agent_two " in texts

    def test_hash_completer_case_insensitive(self):
        """Test that completion is case insensitive."""
        completer = CompletionEngine(agents=["TestAgent"])

        doc = "#test"
        completions = list(completer.complete(doc))
        texts = [c.text for c in completions]

        assert "TestAgent " in texts

    def test_hash_completer_stops_after_space(self):
        """Test that completion stops after agent name and space."""
        completer = CompletionEngine(agents=["test_agent"])

        doc = "#test_agent "
        completions = list(completer.complete(doc))

        # Should return nothing - user is now typing the message
        assert len(completions) == 0

    def test_quiet_hash_completer_shows_agents(self):
        """Test that ## prefix shows agent completions."""
        completer = CompletionEngine(agents=["test_agent", "other_agent"])

        doc = "##te"
        completions = list(completer.complete(doc))
        texts = [c.text for c in completions]

        assert len(completions) == 1
        assert "test_agent " in texts

    def test_quiet_hash_completer_stops_after_space(self):
        """Test that ## completion stops after the agent name and a space."""
        completer = CompletionEngine(agents=["test_agent"])

        doc = "##test_agent "
        completions = list(completer.complete(doc))

        assert len(completions) == 0

    def test_hash_completer_metadata_shows_type(self):
        """Test that completion metadata shows agent type."""
        from fast_agent.agents.agent_types import AgentType

        completer = CompletionEngine(
            agents=["basic_agent", "orchestrator"],
            agent_types={
                "basic_agent": AgentType.BASIC,
                "orchestrator": AgentType.ORCHESTRATOR,
            },
        )

        doc = "#basic"
        completions = list(completer.complete(doc))

        assert len(completions) == 1
        # Metadata should include "# " prefix to distinguish from @ completions
        meta = str(completions[0].display_meta) if completions[0].display_meta else ""
        assert "# " in meta

    def test_hash_completer_no_agents(self):
        """Test completion with no agents."""
        completer = CompletionEngine(agents=[])

        doc = "#te"
        completions = list(completer.complete(doc))

        assert len(completions) == 0

    def test_hash_completer_empty_prefix(self):
        """Test completion with just # shows all agents."""
        completer = CompletionEngine(agents=["agent1", "agent2"])

        doc = "#"
        completions = list(completer.complete(doc))
        texts = [c.text for c in completions]

        assert len(completions) == 2
        assert "agent1 " in texts
        assert "agent2 " in texts


class TestHashAgentCommandPayload:
    """Tests for HashAgentCommand dataclass."""

    def test_hash_agent_command_immutable(self):
        """Test that HashAgentCommand is immutable (frozen)."""
        cmd = HashAgentCommand(agent_name="test", message="hello")

        with pytest.raises(AttributeError):
            setattr(cmd, "agent_name", "other")  # noqa: B010 - frozen assignment is under test

    def test_hash_agent_command_kind(self):
        """Test that kind is always 'hash_agent'."""
        cmd = HashAgentCommand(agent_name="test", message="hello")
        assert cmd.kind == "hash_agent"
        assert cmd.quiet is False

    def test_hash_agent_command_equality(self):
        """Test equality comparison."""
        cmd1 = HashAgentCommand(agent_name="test", message="hello")
        cmd2 = HashAgentCommand(agent_name="test", message="hello")
        cmd3 = HashAgentCommand(agent_name="test", message="world")
        cmd4 = HashAgentCommand(agent_name="test", message="hello", quiet=True)

        assert cmd1 == cmd2
        assert cmd1 != cmd3
        assert cmd1 != cmd4
