import os
import shutil
from pathlib import Path

import pytest

from fast_agent.tools.bubblewrap_environment import BubblewrapEnvironment
from fast_agent.tools.environment_config import BubblewrapEnvironmentSpec
from fast_agent.tools.environment_factory import build_environment
from fast_agent.tools.execution_environment import ShellExecutionRequest


@pytest.mark.asyncio
async def test_missing_bwrap_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda name: None if name == "bwrap" else "/bin/sh")
    env = build_environment(BubblewrapEnvironmentSpec(type="bubblewrap"), workspace_root=tmp_path)
    with pytest.raises(RuntimeError, match="requires 'bwrap'"):
        await env.open()


@pytest.mark.asyncio
@pytest.mark.skipif(not shutil.which("bwrap"), reason="requires bwrap")
@pytest.mark.parametrize("read_only", [False, True])
async def test_offline_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read_only: bool
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "input").write_bytes(b"sample\r\nsecond line\r\n")
    (tmp_path / "private").write_text("outside")
    monkeypatch.setenv("HOST_ONLY_SAMPLE", "private")
    env = build_environment(
        BubblewrapEnvironmentSpec(type="bubblewrap", cwd="repo", read_only=read_only),
        workspace_root=tmp_path,
    )
    assert isinstance(env, BubblewrapEnvironment)
    try:
        try:
            await env.open()
        except RuntimeError as exc:
            if "Operation not permitted" in str(exc) or "non-privileged user namespaces" in str(
                exc
            ):
                pytest.skip(str(exc))
            raise
        assert await env.read_text("input") == "sample\r\nsecond line\r\n"
        with pytest.raises(OSError, match="escapes"):
            await env.read_text("../private")
        result = await env.execute(
            ShellExecutionRequest(
                command='test ! -e ../private && test -z "$HOST_ONLY_SAMPLE" && touch /tmp/marker && readlink /proc/self/ns/net'
            )
        )
        assert result.result.exit_code == 0
        assert result.result.stdout.strip() != os.readlink("/proc/self/ns/net")
        result = await env.execute(ShellExecutionRequest(command="test ! -e /tmp/marker"))
        assert result.result.exit_code == 0
        if read_only:
            with pytest.raises(OSError):
                await env.write_text("output", "new")
            assert not (repo / "output").exists()
        else:
            # 200 KiB of UTF-8 exceeds the single-argument limit on 4 KiB page Linux.
            content = "数据ab\r\n" * 20_480
            await env.write_text("nested/output", content)
            assert (repo / "nested/output").read_bytes() == content.encode("utf-8")
            assert await env.read_text("nested/output") == content
            await env.write_text("nested/output", "")
            assert (repo / "nested/output").read_bytes() == b""
    finally:
        await env.close()
