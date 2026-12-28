from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from fast_agent.a2a.connect import startup_card_headers
from fast_agent.a2a.remote_agent import A2ARemoteAgent
from fast_agent.cli.commands.go import _materialize_a2a_agent_cards
from fast_agent.cli.main import app
from fast_agent.cli.runtime.run_request import AgentRunRequest
from fast_agent.core.agent_card_loader import load_agent_cards


@pytest.mark.parametrize("oauth", [True, False, None])
def test_materialize_a2a_agent_card(oauth: bool | None) -> None:
    tempdir, paths, credentials = _materialize_a2a_agent_cards(
        ["http://127.0.0.1:41241/.well-known/agent-card.json"],
        transport="rest",
        oauth=oauth,
    )
    try:
        assert not credentials
        assert len(paths) == 1
        text = Path(paths[0]).read_text(encoding="utf-8")
        assert "type: a2a" in text
        assert "name: a2a_remote" in text
        assert "url: http://127.0.0.1:41241" in text
        assert "transport: HTTP+JSON" in text
        auth = load_agent_cards(Path(paths[0]))[0].agent_data["a2a"].auth
        if oauth is None:
            assert auth is None
        else:
            assert auth is not None and auth.oauth is oauth
        assert "relative_card_path: /.well-known/agent-card.json" in text
    finally:
        tempdir.cleanup()


def test_go_keeps_a2a_auth_in_memory_for_the_original_card_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    seen = []

    def load_headers(card: Path) -> dict[str, str]:
        data = load_agent_cards(card)[0].agent_data
        assert not data["a2a"].headers
        agent = A2ARemoteAgent(config=data["config"], a2a_config=data["a2a"])
        return agent._explicit_headers

    def run(request: AgentRunRequest) -> None:
        assert request.agent_cards
        path = Path(request.agent_cards[0])
        text = path.read_text(encoding="utf-8")
        assert "explicit-token" not in text
        assert "headers:" not in text
        seen.append(load_headers(path))
        copy = path.with_name("copy.yaml")
        copy.write_text(text)
        assert not load_headers(copy)
        path.write_text(text.replace("demo.hf.space", "other.hf.space"))
        assert not load_headers(path)

    monkeypatch.setattr("fast_agent.cli.commands.go.run_request", run)
    result = CliRunner().invoke(
        app,
        ["go", "--a2a", "https://demo.hf.space", "--auth", "Bearer explicit-token", "-m", "hello"],
    )
    assert result.exit_code == 0, result.exception
    assert seen == [{"Authorization": "Bearer explicit-token"}]
    assert startup_card_headers.get() is None


def test_materialize_a2a_rejects_bad_transport() -> None:
    with pytest.raises(typer.BadParameter):
        _materialize_a2a_agent_cards(["http://127.0.0.1:41241"], transport="bogus")
