from __future__ import annotations

from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler
from threading import Thread

import pytest

from fast_agent.integrations import herdr_lifecycle


@pytest.fixture(autouse=True)
def isolate_parent_agent_runtime(monkeypatch: pytest.MonkeyPatch):
    """Keep child CLIs and lifecycle reporting independent of the invoking agent."""
    herdr_lifecycle._reset_for_tests()
    monkeypatch.delenv("HERDR_ENV", raising=False)
    monkeypatch.delenv("HERDR_SOCKET_PATH", raising=False)
    monkeypatch.delenv("HERDR_PANE_ID", raising=False)
    monkeypatch.delenv("HC_TERMINAL_ID", raising=False)
    monkeypatch.delenv("HC_TERMINAL_SOCKET", raising=False)
    monkeypatch.delenv("FAST_AGENT_SHELL_CHILD", raising=False)
    # A parent session started with PTC__ENABLED must not change PTC defaults under test.
    monkeypatch.delenv("PTC__ENABLED", raising=False)
    monkeypatch.setenv("FAST_AGENT_DISABLE_PROGRAM_STATUS", "1")
    yield
    herdr_lifecycle._reset_for_tests()


@pytest.fixture
def http_instruction(tmp_path, monkeypatch):
    """Serve a known instruction over HTTP without depending on an external host."""
    content = "Respond in short sentences."
    (tmp_path / "instruction.md").write_text(content, encoding="utf-8")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    handler = partial(SimpleHTTPRequestHandler, directory=tmp_path)
    with HTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/instruction.md", content
        finally:
            server.shutdown()
            thread.join()
