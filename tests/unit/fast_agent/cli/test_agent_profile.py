"""The CLI and Hub SDK must use the same identity, without switching the saved login."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from typing import TYPE_CHECKING

import httpx2
import pytest
from huggingface_hub import HfApi, constants, get_token
from typer.testing import CliRunner

from fast_agent.cli.commands import acp, go, serve
from fast_agent.cli.main import app
from fast_agent.config import Settings
from fast_agent.llm.model_url_discovery import resolve_model_url_auth
from fast_agent.llm.provider_key_manager import ProviderKeyManager
from fast_agent.llm.provider_types import Provider
from fast_agent.mcp.auth.context import request_bearer_token
from fast_agent.ui.live.stream_renderer import strip_ansi
from fast_agent.ui.model_picker_common import provider_credential_summary
from fast_agent.utils.huggingface_hub import use_huggingface_profile

if TYPE_CHECKING:
    from fast_agent.cli.runtime.run_request import AgentRunRequest


@pytest.fixture(autouse=True)
def hub_login(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    stored = tmp_path / "stored_tokens"
    stored.write_text("[oauth-work]\nhf_token = hf_worker\n[oauth-other]\nhf_token = hf_other\n")
    active = tmp_path / "token"
    active.write_text("hf_active")
    monkeypatch.setattr(constants, "HF_STORED_TOKENS_PATH", str(stored))
    monkeypatch.setattr(constants, "HF_TOKEN_PATH", str(active))
    monkeypatch.setenv("HF_TOKEN", "hf_owner")
    monkeypatch.delenv("FAST_AGENT_SERVE_OAUTH", raising=False)
    monkeypatch.delenv("HF_OIDC_RESOURCE", raising=False)
    monkeypatch.setattr(go, "_maybe_offer_recommended_plugins", lambda *_a, **_kw: None)
    monkeypatch.setattr(go, "_resolve_request_update_notice", lambda **_kw: None)


@pytest.mark.parametrize(
    "args",
    [
        ["--agent-profile", "work"],
        ["--agent-profile", "work", "go"],
        ["go", "--agent-profile=work"],
        ["serve", "--agent-profile", "work"],
        ["serve", "a2a", "--agent-profile", "work"],
        ["acp", "--agent-profile", "work"],
    ],
)
def test_agent_profile_is_scoped_to_invocation(
    args: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = HfApi(endpoint="https://hub.invalid")
    sent: list[str] = []

    def capture(
        _client: httpx2.Client, request: httpx2.Request, **kwargs: object
    ) -> httpx2.Response:
        sent.append(request.headers["authorization"])
        return httpx2.Response(200, json={"id": "org/example"}, request=request)

    def run(request: AgentRunRequest) -> None:
        assert os.environ["HF_PROFILE"] == "work"
        assert os.environ["HF_TOKEN"] == "hf_owner"
        assert ProviderKeyManager.get_api_key("hf", Settings()) == "hf_worker"
        assert request.startup_mcp_servers
        server = next(iter(request.startup_mcp_servers.values()))
        assert server.headers == {"Authorization": "Bearer hf_worker"}
        client.model_info("org/example", token=True)

    monkeypatch.setattr(httpx2.Client, "send", capture)
    for command in (go, serve, acp):
        monkeypatch.setattr(command, "run_request", run)
    with use_huggingface_profile("other"):
        result = CliRunner().invoke(
            app, [*args, "--url", "https://huggingface.co/mcp", "--no-home"]
        )
        assert result.exit_code == 0, (result.output, result.exception)
        assert sent == ["Bearer hf_worker"]
        assert os.environ["HF_PROFILE"] == "other"
        assert get_token() == "hf_other"
    assert (tmp_path / "token").read_text() == "hf_active"


def test_profile_alone_starts_an_interactive_session(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[AgentRunRequest] = []
    monkeypatch.setattr(go, "run_request", captured.append)
    result = CliRunner().invoke(app, ["--agent-profile", "work"])
    assert result.exit_code == 0, result.output
    (request,) = captured
    assert request.is_repl


@pytest.mark.parametrize("name", ["unknown", "   "])
def test_invalid_agent_profile_stops_before_launch(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setattr(go, "run_request", lambda _: pytest.fail("must not run as the owner"))
    with use_huggingface_profile("other"):
        result = CliRunner().invoke(app, ["go", "--agent-profile", name])
        assert result.exit_code == 2
        output = strip_ansi(result.output)
        assert "--agent-profile" in output
        assert "hf_owner" not in output
        assert get_token() == "hf_other"


def test_profile_respects_explicit_keys_request_auth_and_endpoint_isolation() -> None:
    endpoint = "https://example.endpoints.huggingface.cloud"
    explicit = {"hf": {"api_key": "hf_config"}}
    with use_huggingface_profile("work"):
        assert ProviderKeyManager.get_api_key("huggingface", {}) == "hf_worker"
        assert provider_credential_summary(Provider.HUGGINGFACE, {}).label == "hf profile"
        assert ProviderKeyManager.get_api_key("hf", explicit) == "hf_config"
        saved = request_bearer_token.set("hf_caller")
        try:
            assert ProviderKeyManager.get_api_key("hf", explicit) == "hf_caller"
        finally:
            request_bearer_token.reset(saved)

        assert resolve_model_url_auth(endpoint).token is None
        assert resolve_model_url_auth(endpoint, config=explicit).token == "hf_config"
        assert resolve_model_url_auth(endpoint, api_key_env="HF_TOKEN").token == "hf_owner"


@pytest.mark.parametrize("profile", ["work", "missing"])
def test_hf_profile_environment_takes_precedence_even_if_missing(
    tmp_path: Path, profile: str
) -> None:
    # The SDK reads HF_PROFILE at import, so test a real process startup.
    script = dedent("""\
        import os
        from huggingface_hub import get_token
        from fast_agent.llm.provider_key_manager import ProviderKeyManager
        from fast_agent.mcp.hf_auth import add_hf_auth_header
        from hf_inference_acp.hf_config import discover_hf_token

        expected = 'hf_worker' if os.environ['HF_PROFILE'] == 'work' else None
        assert get_token() == expected
        assert ProviderKeyManager.get_optional_api_key('hf', {}) == expected
        assert discover_hf_token({})[0] == expected
        headers = add_hf_auth_header('https://huggingface.co/mcp', None)
        assert headers == ({'Authorization': 'Bearer hf_worker'} if expected else None)
        """)
    package = Path(__file__).resolve().parents[4] / "publish" / "hf-inference-acp" / "src"
    env = {
        **os.environ,
        "HF_HOME": str(tmp_path),
        "HF_TOKEN_PATH": str(tmp_path / "token"),
        "HF_PROFILE": profile,
        "PYTHONPATH": str(package),
    }
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
