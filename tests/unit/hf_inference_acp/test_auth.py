"""HF ACP uses the selected identity without exporting credentials into the process."""

from __future__ import annotations

import importlib
import os
from pathlib import Path

import pytest
from huggingface_hub import constants

from fast_agent.config import HuggingFaceSettings, MCPServerSettings, Settings
from fast_agent.context import Context
from fast_agent.mcp.auth.context import request_bearer_token
from fast_agent.mcp_server_registry import ServerRegistry
from fast_agent.utils.huggingface_hub import use_huggingface_profile


@pytest.mark.parametrize("configured_key", [None, "hf_config"])
def test_acp_profile_and_config_are_not_exported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, configured_key: str | None
) -> None:
    package = Path(__file__).resolve().parents[3] / "publish" / "hf-inference-acp" / "src"
    monkeypatch.syspath_prepend(str(package))
    auth = importlib.import_module("hf_inference_acp.hf_config")
    stored = tmp_path / "stored_tokens"
    stored.write_text("[oauth-reviewer]\nhf_token = hf_review\n")
    monkeypatch.setattr(constants, "HF_STORED_TOKENS_PATH", str(stored))
    monkeypatch.delenv("HF_TOKEN", raising=False)

    config = Settings(hf=HuggingFaceSettings(api_key=configured_key))
    registry = ServerRegistry()
    registry.register_central(
        "huggingface", MCPServerSettings(transport="http", url="https://huggingface.co/mcp")
    )
    server = registry.registry["huggingface"]
    context = Context(config=config, server_registry=registry)
    with use_huggingface_profile("reviewer"):
        token = configured_key or "hf_review"
        assert auth.discover_hf_token(config) == (token, "config" if configured_key else "profile")
        saved = request_bearer_token.set("hf_caller")
        try:
            assert auth.configure_hf_mcp_auth(context)
        finally:
            request_bearer_token.reset(saved)
        assert server.headers == {"Authorization": f"Bearer {token}"}
        assert "HF_TOKEN" not in os.environ

        monkeypatch.setenv("HF_TOKEN", "hf_owner")
        server.headers = {"X-HF-Authorization": "Bearer hf_explicit"}
        assert auth.configure_hf_mcp_auth(context)
        assert server.headers == {"X-HF-Authorization": "Bearer hf_explicit"}
        assert os.environ["HF_TOKEN"] == "hf_owner"
