from __future__ import annotations

import asyncio
import json
import sys
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from acp.exceptions import RequestError
from acp.schema import (
    AgentMessageChunk,
    AuthCapabilities,
    ClientCapabilities,
    FileSystemCapabilities,
    Implementation,
    TerminalAuthMethod,
    TextContentBlock,
)
from acp.stdio import spawn_agent_process

from tests.support.acp_helpers import initialize_agent as _initialize_agent

if TYPE_CHECKING:
    from fast_agent.acp.types import ACPContentBlock

TEST_DIR = Path(__file__).parent
if str(TEST_DIR) not in sys.path:
    sys.path.append(str(TEST_DIR))

from test_client import TestClient  # noqa: E402


@pytest.mark.asyncio
@pytest.mark.integration
async def test_acp_initialize_survives_missing_provider_keys_and_prompts_fail_lazily(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "fast-agent.yaml"
    config_path.write_text(
        textwrap.dedent(
            """
            default_model: gpt-4.1
            logger:
              type: file
              level: info
              progress_display: false
              show_chat: false
              show_tools: false
            """
        )
    )

    cmd = [
        sys.executable,
        "-m",
        "fast_agent.cli",
        "serve",
        "--config-path",
        str(config_path),
        "--transport",
        "acp",
        "--name",
        "fast-agent-acp-auth-test",
    ]
    client = TestClient()
    home = tmp_path / ".fast-agent"
    async with spawn_agent_process(
        lambda _: client,
        *cmd,
        cwd=tmp_path,
        env={
            "FAST_AGENT_HOME": str(home),
            "HOME": str(tmp_path),
            "OPENAI_API_KEY": "",
            "ANTHROPIC_API_KEY": "",
            "AZURE_API_KEY": "",
            "CODEX_API_KEY": "",
            "HF_TOKEN": "",
        },
    ) as (connection, process):
        init_response = await _initialize_agent(
            connection,
            process,
            protocol_version=1,
            client_capabilities=ClientCapabilities(
                fs=FileSystemCapabilities(read_text_file=True, write_text_file=True),
                terminal=False,
            ),
            client_info=Implementation(name="pytest-auth-client", version="0.0.1"),
        )

        assert init_response.auth_methods == []
        assert init_response.agent_capabilities is not None
        assert init_response.agent_capabilities.auth is not None
        assert init_response.agent_capabilities.auth.status is not None
        assert (await connection.auth_status()).state == "unauthenticated"

        session_response = await connection.new_session(mcp_servers=[], cwd=str(tmp_path))
        assert session_response.session_id

        with pytest.raises(RequestError) as exc_info:
            await connection.prompt(
                session_id=session_response.session_id,
                prompt=[TextContentBlock(text="hello")],
            )

        for command in ("/setup", "/login private-argument-marker"):
            result = await connection.prompt(
                session_id=session_response.session_id, prompt=[TextContentBlock(text=command)]
            )
            assert result.stop_reason == "end_turn"
        messages = [
            item["update"].content.text
            for item in client.notifications
            if isinstance(item["update"], AgentMessageChunk)
            and isinstance(item["update"].content, TextContentBlock)
        ]
        assert any("OpenAI" in message and "OPENAI_API_KEY" in message for message in messages)
        assert any("without arguments" in message for message in messages)
        assert all("private-argument-marker" not in message for message in messages)

    assert exc_info.value.code == -32000
    data = exc_info.value.data
    assert isinstance(data, dict)
    assert data["reason"] == "credentials_required"
    assert data["configFile"] == "fast-agent.secrets.yaml"
    # Some clients (including Toad) display only error.data.details on prompt failures.
    assert "OPENAI_API_KEY" in data["details"]
    assert "Restart" in data["details"]
    assert data["envVars"] == ["OPENAI_API_KEY"]
    assert "OpenAI" in str(exc_info.value)
    assert "Restart" in str(exc_info.value)
    assert all(
        "private-argument-marker" not in path.read_text() for path in tmp_path.rglob("*.jsonl")
    )


class _AuthClient(TestClient):
    def __init__(self) -> None:
        super().__init__()
        self.states: list[str] = []

    async def auth_status_update(self, state, accounts=None, **kwargs) -> None:
        self.states.append(state)


@pytest.mark.asyncio
@pytest.mark.integration
async def test_acp_streamed_401_requires_reconnect_without_leaking_credentials(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    old_key = "old-test-credential-secret-marker"
    new_key = "new-test-credential-secret-marker"
    diagnostic = "upstream-private-auth-diagnostic-marker"
    calls: list[str] = []
    requests: list[str] = []
    bad_status = 403
    accepted_key: str | None = None

    async def serve_model(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            raw_headers = (await reader.readuntil(b"\r\n\r\n")).decode()
            request_line, *headers = raw_headers.strip().split("\r\n")
            fields = {
                name.lower(): value.strip()
                for name, _, value in (header.partition(":") for header in headers)
            }
            requests.append(request_line)
            await reader.readexactly(int(fields.get("content-length", "0")))
            if request_line == "GET /v1/models HTTP/1.1":
                status = 200
                content_type = "application/json"
                body = b'{"object":"list","data":[{"id":"gpt-4.1","object":"model"}]}'
            else:
                assert request_line == "POST /v1/chat/completions HTTP/1.1"
                calls.append(fields["authorization"])
                if calls[-1] == f"Bearer {accepted_key}":
                    status = 200
                    chunk = {
                        "id": "turn-test",
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": "gpt-4.1",
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": "reconnected"},
                                "finish_reason": "stop",
                            }
                        ],
                    }
                    body = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
                    content_type = "text/event-stream"
                else:
                    status = bad_status
                    body = json.dumps({"error": {"message": f"{diagnostic} {old_key}"}}).encode()
                    content_type = "application/json"
            writer.write(
                (
                    f"HTTP/1.1 {status} Test\r\nContent-Type: {content_type}\r\n"
                    f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n"
                ).encode()
                + body
            )
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    http = await asyncio.start_server(serve_model, "127.0.0.1", 0)
    async with http:
        port = http.sockets[0].getsockname()[1]
        (tmp_path / "fast-agent.yaml").write_text(
            f"default_model: openai.gpt-4.1\n"
            f"openai:\n  base_url: http://127.0.0.1:{port}/v1\n"
            "llm_retries: 0\nlogger:\n  type: file\n  level: info\n"
            "  progress_display: false\n  show_chat: false\n  show_tools: false\n"
        )
        secrets = tmp_path / "fast-agent.secrets.yaml"
        secrets.write_text(f"openai:\n  api_key: {old_key}\n")
        env = {
            "HOME": str(tmp_path),
            "FAST_AGENT_HOME": str(tmp_path / ".fast-agent"),
            "OPENAI_API_KEY": "",
            "HTTP_PROXY": "",
            "HTTPS_PROXY": "",
            "ALL_PROXY": "",
        }
        cmd = [sys.executable, "-m", "fast_agent.cli", "serve", "--transport", "acp"]
        client = _AuthClient()
        prompt: list[ACPContentBlock] = [TextContentBlock(text="retry this draft")]

        async with spawn_agent_process(client, *cmd, cwd=tmp_path, env=env) as (conn, proc):
            await _initialize_agent(
                conn,
                proc,
                protocol_version=1,
                client_capabilities=ClientCapabilities(),
                client_info=Implementation(name="synthetic-auth", version="1"),
            )
            before_status = requests.copy()
            assert (await conn.auth_status()).state == "authenticated"
            assert requests == before_status
            assert calls == []
            session_id = (await conn.new_session(cwd=str(tmp_path), mcp_servers=[])).session_id

            with pytest.raises(RequestError) as forbidden:
                await conn.prompt(session_id=session_id, prompt=prompt)
            assert forbidden.value.code == -32603
            assert isinstance(forbidden.value.data, dict)
            assert forbidden.value.data["statusCode"] == 403
            assert "permission" in forbidden.value.data["details"]
            assert diagnostic not in str(forbidden.value.data)
            assert (await conn.auth_status()).state == "authenticated"
            assert not client.states

            bad_status = 429
            with pytest.raises(RequestError, match="rate limiting") as limited:
                await conn.prompt(session_id=session_id, prompt=prompt)
            assert limited.value.code == -32603
            assert isinstance(limited.value.data, dict)
            assert "rate limiting" in limited.value.data["details"]
            assert (await conn.auth_status()).state == "authenticated"
            assert not client.states

            bad_status = 401
            with pytest.raises(RequestError) as rejected:
                await conn.prompt(session_id=session_id, prompt=prompt)
            assert rejected.value.code == -32000
            assert isinstance(rejected.value.data, dict)
            assert rejected.value.data["reason"] == "rejected"
            assert "rejected" in rejected.value.data["details"]
            assert "OPENAI_API_KEY" in str(rejected.value)
            assert client.states == ["unauthenticated"]
            assert (await conn.auth_status()).state == "unauthenticated"
            assert old_key not in str(rejected.value) + str(rejected.value.data)
            assert diagnostic not in str(rejected.value) + str(rejected.value.data)

            # A transient rejection doesn't latch the state forever if an
            # explicit default-route turn actually succeeds later.
            accepted_key = old_key
            assert (
                await conn.prompt(session_id=session_id, prompt=prompt)
            ).stop_reason == "end_turn"
            assert (await conn.auth_status()).state == "authenticated"
            assert client.states == ["unauthenticated", "authenticated"]

            accepted_key = new_key
            with pytest.raises(RequestError) as still_old:
                await conn.prompt(session_id=session_id, prompt=prompt)
            assert still_old.value.code == -32000
            secrets.write_text(f"openai:\n  api_key: {new_key}\n")
            assert (await conn.auth_status()).state == "unauthenticated"
            with pytest.raises(RequestError) as cannot_claim_success:
                await conn.authenticate(method_id="fast-agent-ai-secrets")
            assert cannot_claim_success.value.code == -32602

        assert calls == [f"Bearer {old_key}"] * 5
        async with spawn_agent_process(client, *cmd, cwd=tmp_path, env=env) as (conn, proc):
            await _initialize_agent(
                conn,
                proc,
                protocol_version=1,
                client_capabilities=ClientCapabilities(),
                client_info=Implementation(name="synthetic-auth", version="1"),
            )
            assert (await conn.auth_status()).state == "authenticated"
            session_id = (await conn.new_session(cwd=str(tmp_path), mcp_servers=[])).session_id
            result = await conn.prompt(session_id=session_id, prompt=prompt)
            assert result.stop_reason == "end_turn"

    assert calls == [f"Bearer {old_key}"] * 5 + [f"Bearer {new_key}"]
    output = capfd.readouterr()
    logs = output.out + output.err + "".join(path.read_text() for path in tmp_path.rglob("*.jsonl"))
    assert old_key not in logs
    assert new_key not in logs
    assert diagnostic not in logs


@pytest.mark.asyncio
@pytest.mark.integration
async def test_codex_terminal_method_appends_to_wrapper_and_rechecks_on_reconnect(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "work"
    workspace.mkdir()
    # Replace the OAuth backend only in the explicitly launched login process.
    # The ACP launch reads real local credential state, but never calls a provider.
    launcher = textwrap.dedent(
        """
        import base64
        import json
        import os
        import sys
        from pathlib import Path
        from types import SimpleNamespace

        from fast_agent.cli.commands.acp import main

        if "--acp-login" in sys.argv:
            from fast_agent.auth import providers
            from fast_agent.auth.credentials import OAuthCredential, save_oauth_credential
            from fast_agent.llm.provider.openai.codex_oauth import CODEX_AUTH_CLAIM

            def fake_login():
                mode = os.environ.get("TEST_LOGIN_RESULT")
                if mode == "cancel":
                    raise KeyboardInterrupt
                if mode == "fail":
                    raise RuntimeError("private-login-error-marker")
                assert Path.cwd().name == "work"
                claims = {CODEX_AUTH_CLAIM: {"chatgpt_account_id": "test-account"}}
                encoded = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode()
                save_oauth_credential("codex", OAuthCredential(access_token=f"x.{encoded}.x"))

            def provider(name):
                assert name == "codex"
                return SimpleNamespace(login=fake_login)

            providers.get_oauth_provider = provider
        main()
        """
    )
    options = [
        "-x",
        "--workspace",
        str(workspace),
        "--home",
        str(tmp_path / "agent-home"),
    ]
    base_cmd = [sys.executable, "-c", launcher, *options]
    env = {
        "HOME": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path / "xdg"),
        "FAST_AGENT_AUTH_FILE": "auth-test.json",
        "FAST_AGENT_MODEL": "codexplan",
        "CODEX_API_KEY": "",
    }
    client = _AuthClient()
    capabilities = ClientCapabilities(auth=AuthCapabilities(terminal=True))

    async def initialize(conn, proc, caps):
        return await _initialize_agent(
            conn,
            proc,
            protocol_version=1,
            client_capabilities=caps,
            client_info=Implementation(name="synthetic-terminal-auth", version="1"),
        )

    async with spawn_agent_process(client, *base_cmd, cwd=tmp_path, env=env) as (conn, proc):
        init = await initialize(conn, proc, capabilities)
        assert (await conn.auth_status()).state == "unauthenticated"
        assert init.auth_methods is not None and len(init.auth_methods) == 1
        method = init.auth_methods[0]
        assert isinstance(method, TerminalAuthMethod)
        assert method.env is None
        assert method.args == ["--acp-login", "codex"]
        with pytest.raises(RequestError) as wrong_flow:
            await conn.authenticate(method_id=method.id)
        assert wrong_flow.value.code == -32602

    # Registry-style invocation from a clean home: the wrapper gets only -x
    # and the model comes from FAST_AGENT_MODEL. No fake login is invoked.
    async with spawn_agent_process(
        client, sys.executable, "-c", launcher, "-x", cwd=workspace, env=env
    ) as (conn, proc):
        init = await initialize(conn, proc, ClientCapabilities(terminal=True))
        assert init.auth_methods == []  # Tool terminals do not imply login terminals.
        session = await conn.new_session(cwd=str(workspace))
        with pytest.raises(RequestError) as missing:
            await conn.prompt(session_id=session.session_id, prompt=[TextContentBlock(text="test")])
        assert missing.value.code == -32000
        assert isinstance(missing.value.data, dict)
        assert "uvx fast-agent-acp auth provider login codex" in str(missing.value)
        assert "login codex" in missing.value.data["details"]
        assert (await conn.auth_status()).state == "unauthenticated"

    root_cmd = [sys.executable, "-m", "fast_agent.cli", "serve", "--transport", "acp", *options]
    async with spawn_agent_process(client, *root_cmd, cwd=tmp_path, env=env) as (conn, proc):
        init = await initialize(conn, proc, capabilities)
        assert init.auth_methods == []  # This command doesn't understand --acp-login.

    for outcome, expected_code in (("cancel", 130), ("fail", 1), ("success", 0)):
        proc = await asyncio.create_subprocess_exec(
            *base_cmd,
            *method.args,
            cwd=tmp_path,
            env={**env, "TEST_LOGIN_RESULT": outcome},
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=15)
        assert proc.returncode == expected_code, (stdout, stderr)
        assert b"private-login-error-marker" not in stdout + stderr
        assert (workspace / "auth-test.json").exists() == (outcome == "success")

    async with spawn_agent_process(client, *base_cmd, cwd=tmp_path, env=env) as (conn, proc):
        await initialize(conn, proc, capabilities)
        assert (await conn.auth_status()).state == "authenticated"
