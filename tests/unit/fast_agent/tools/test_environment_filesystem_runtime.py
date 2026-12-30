from __future__ import annotations

import base64
import logging
import posixpath
import struct
import tempfile
import zlib
from io import BytesIO
from pathlib import Path

import pytest
from mcp_types import ImageContent, TextContent
from PIL import Image

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import Settings, ShellSettings
from fast_agent.context import Context
from fast_agent.skills.registry import SkillRegistry
from fast_agent.tools.environment_filesystem_runtime import EnvironmentFilesystemRuntime
from fast_agent.tools.execution_environment import (
    EnvironmentFileEntry,
    ShellExecution,
    ShellExecutionCallbacks,
    ShellExecutionOptions,
    ShellExecutionRequest,
    ShellExecutionResult,
    ShellRuntimeInfo,
)
from fast_agent.tools.file_read_access import TOOL_FILE_READS
from fast_agent.tools.local_filesystem_runtime import LocalFilesystemRuntime
from fast_agent.tools.local_shell_executor import LocalEnvironment
from fast_agent.tools.skill_reader import READ_SKILL_TOOL_NAME

_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _image_bytes(image_format: str) -> bytes:
    output = BytesIO()
    Image.new("RGB", (1, 1), color="blue").save(output, format=image_format)
    return output.getvalue()


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    checksum = zlib.crc32(chunk_type + data)
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", checksum)


def _png_with_excess_raster_data() -> bytes:
    width, height = 262, 250
    raster = b"".join(b"\0" + b"\0\0\0" * 263 for _ in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(raster))
        + _png_chunk(b"IEND", b"")
    )


class FakeEnvironment:
    def __init__(self, cwd: str = "/workspace") -> None:
        self._cwd = cwd
        self.files: dict[str, str] = {}
        self.binary_files: dict[str, bytes] = {}
        self.removed: list[str] = []
        self.requests: list[ShellExecutionRequest] = []

    async def open(self) -> None:
        return None

    @property
    def cwd(self) -> str:
        return self._cwd

    def resolve_path(self, path: str) -> str:
        if path.startswith("/"):
            return path
        return f"{self._cwd.rstrip('/')}/{path}"

    def runtime_info(self) -> ShellRuntimeInfo:
        return ShellRuntimeInfo(name="bash", kind="remote", provider="fake")

    async def execute(
        self,
        request: ShellExecutionRequest,
        *,
        callbacks: ShellExecutionCallbacks | None = None,
    ) -> ShellExecution:
        del callbacks
        self.requests.append(request)
        return ShellExecution(
            result=ShellExecutionResult(stdout="remote", stderr="", exit_code=0),
            options=ShellExecutionOptions(),
        )

    async def read_text(self, path: str) -> str:
        return self.files[self.resolve_path(path)]

    async def write_text(self, path: str, content: str) -> None:
        self.files[self.resolve_path(path)] = content

    async def read_bytes(self, path: str) -> bytes:
        resolved = self.resolve_path(path)
        binary_content = self.binary_files.get(resolved)
        if binary_content is not None:
            return binary_content
        return self.files[resolved].encode("utf-8")

    async def write_bytes(self, path: str, content: bytes) -> None:
        self.binary_files[self.resolve_path(path)] = content

    async def exists(self, path: str) -> bool:
        resolved = self.resolve_path(path)
        return resolved in self.files or resolved in self.binary_files

    async def list_dir(self, path: str) -> list[EnvironmentFileEntry]:
        resolved = self.resolve_path(path).rstrip("/")
        entries: list[EnvironmentFileEntry] = []
        seen_directories: set[str] = set()
        for file_path in sorted({*self.files, *self.binary_files}):
            if not file_path.startswith(f"{resolved}/"):
                continue
            relative = file_path[len(resolved) + 1 :]
            name = relative.split("/", 1)[0]
            entry_path = f"{resolved}/{name}"
            if "/" in relative:
                if name in seen_directories:
                    continue
                seen_directories.add(name)
                entries.append(EnvironmentFileEntry(path=entry_path, name=name, kind="directory"))
            else:
                entries.append(EnvironmentFileEntry(path=entry_path, name=name, kind="file"))
        return entries

    async def mkdir(self, path: str) -> None:
        del path

    async def remove(self, path: str) -> None:
        resolved = self.resolve_path(path)
        self.removed.append(resolved)
        self.files.pop(resolved, None)

    async def close(self) -> None:
        return None


class ShellOnlyEnvironment:
    def __init__(self, cwd: str = "/workspace") -> None:
        self._cwd = cwd
        self.requests: list[ShellExecutionRequest] = []

    async def open(self) -> None:
        return None

    @property
    def cwd(self) -> str:
        return self._cwd

    def runtime_info(self) -> ShellRuntimeInfo:
        return ShellRuntimeInfo(name="bash", kind="remote", provider="fake")

    async def execute(
        self,
        request: ShellExecutionRequest,
        *,
        callbacks: ShellExecutionCallbacks | None = None,
    ) -> ShellExecution:
        del callbacks
        self.requests.append(request)
        return ShellExecution(
            result=ShellExecutionResult(stdout="remote", stderr="", exit_code=0),
            options=ShellExecutionOptions(),
        )

    async def close(self) -> None:
        return None


def _text(result) -> str:
    assert result.content is not None
    assert isinstance(result.content[0], TextContent)
    return result.content[0].text


@pytest.mark.asyncio
async def test_environment_filesystem_runtime_reads_and_writes_remote_files() -> None:
    env = FakeEnvironment()
    runtime = EnvironmentFilesystemRuntime(env, enable_read=True, enable_write=True)

    write = await runtime.call_tool(
        "write_text_file",
        {"path": "notes.txt", "content": "hello\nworld\n"},
    )
    read = await runtime.call_tool("read_text_file", {"path": "notes.txt", "line": 2})

    assert write.is_error is False
    assert read.is_error is False
    assert env.files["/workspace/notes.txt"] == "hello\nworld\n"
    assert _text(read) == "world"


@pytest.mark.asyncio
async def test_environment_filesystem_runtime_preserves_full_file_content() -> None:
    env = FakeEnvironment()
    env.files["/workspace/notes.txt"] = "hello\r\nworld\r\n"
    runtime = EnvironmentFilesystemRuntime(env, enable_read=True, enable_write=True)

    read = await runtime.call_tool("read_text_file", {"path": "notes.txt"})

    assert read.is_error is False
    assert _text(read) == "hello\r\nworld\r\n"


@pytest.mark.asyncio
async def test_environment_filesystem_runtime_attaches_environment_media() -> None:
    from fast_agent.ui.terminal_images import extract_image_artifacts

    env = FakeEnvironment()
    env.binary_files["/workspace/image #1.png"] = _PNG_BYTES
    runtime = EnvironmentFilesystemRuntime(env, enable_attach_media="on")

    tool_names = {tool.name for tool in runtime.tools}
    result = await runtime.call_tool(
        "attach_media",
        {"source": "image #1.png", "mime_type": "image/png"},
    )
    pending = runtime.consume_pending_media_attachments()

    assert "attach_media" in tool_names
    assert result.is_error is False
    assert "Staged image #1.png as embedded image/png media input" in _text(result)
    assert len(pending) == 1
    assert isinstance(pending[0], ImageContent)
    [artifact] = extract_image_artifacts(pending)
    assert artifact.uri == "file:///workspace/image%20%231.png"


@pytest.mark.asyncio
@pytest.mark.parametrize("runtime_kind", ["local", "environment"])
async def test_filesystem_runtimes_normalize_png_with_excess_raster_data(
    runtime_kind: str,
    tmp_path: Path,
) -> None:
    malformed_png = _png_with_excess_raster_data()
    with Image.open(BytesIO(malformed_png)) as image:
        image.verify()
    with Image.open(BytesIO(malformed_png)) as image:
        image.load()

    if runtime_kind == "local":
        image_path = tmp_path / "crop.png"
        image_path.write_bytes(malformed_png)
        runtime = LocalFilesystemRuntime(
            logging.getLogger("local-filesystem-runtime-test"),
            enable_attach_media="on",
            working_directory=tmp_path,
        )
        result = await runtime.attach_media({"source": "crop.png", "mime_type": "image/png"})
    else:
        env = FakeEnvironment()
        env.binary_files["/workspace/crop.png"] = malformed_png
        runtime = EnvironmentFilesystemRuntime(env, enable_attach_media="on")
        result = await runtime.call_tool(
            "attach_media",
            {"source": "crop.png", "mime_type": "image/png"},
        )

    assert result.is_error is False
    pending = runtime.consume_pending_media_attachments()
    assert len(pending) == 1
    assert isinstance(pending[0], ImageContent)
    normalized_png = base64.b64decode(pending[0].data)
    assert normalized_png != malformed_png
    with Image.open(BytesIO(normalized_png)) as image:
        image.load()
        assert image.size == (262, 250)
        assert image.getpixel((261, 249)) == (0, 0, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("data", "error"),
    [
        (
            b"not an image",
            "does not contain valid 'image/png' data",
        ),
        (
            b"\x89PNG\r\n\x1a\ntruncated",
            "does not contain valid 'image/png' data",
        ),
    ],
)
async def test_environment_filesystem_runtime_rejects_invalid_image_data(
    data: bytes,
    error: str,
) -> None:
    env = FakeEnvironment()
    env.binary_files["/workspace/image.png"] = data
    runtime = EnvironmentFilesystemRuntime(env, enable_attach_media="on")

    result = await runtime.call_tool(
        "attach_media",
        {"source": "image.png", "mime_type": "image/png"},
    )

    assert result.is_error is True
    assert error in _text(result)
    assert runtime.consume_pending_media_attachments() == []


@pytest.mark.asyncio
async def test_environment_filesystem_runtime_converts_ppm_to_png() -> None:
    env = FakeEnvironment()
    env.binary_files["/workspace/screen.ppm"] = b"P6\n1 1\n255\n\x00\x00\x00"
    runtime = EnvironmentFilesystemRuntime(env, enable_attach_media="on")

    result = await runtime.call_tool(
        "attach_media",
        {"source": "screen.ppm", "mime_type": "image/png"},
    )
    pending = runtime.consume_pending_media_attachments()

    assert result.is_error is False
    assert "Converted screen.ppm from image/x-portable-anymap to image/png" in _text(result)
    assert len(pending) == 1
    assert isinstance(pending[0], ImageContent)
    assert pending[0].mime_type == "image/png"
    assert base64.b64decode(pending[0].data).startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.asyncio
async def test_environment_filesystem_runtime_detects_pillow_image_without_known_mime() -> None:
    env = FakeEnvironment()
    env.binary_files["/workspace/screen.tga"] = _image_bytes("TGA")
    runtime = EnvironmentFilesystemRuntime(env, enable_attach_media="on")

    result = await runtime.call_tool("attach_media", {"source": "screen.tga"})
    pending = runtime.consume_pending_media_attachments()

    assert result.is_error is False
    assert "Converted screen.tga from image/x-tga to image/png" in _text(result)
    assert len(pending) == 1
    assert isinstance(pending[0], ImageContent)
    assert pending[0].mime_type == "image/png"
    assert base64.b64decode(pending[0].data).startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.asyncio
async def test_environment_filesystem_runtime_hides_attach_media_without_byte_reads() -> None:
    class TextOnlyEnvironment:
        def __init__(self) -> None:
            self._inner = FakeEnvironment()

        @property
        def cwd(self) -> str:
            return self._inner.cwd

        def resolve_path(self, path: str) -> str:
            return self._inner.resolve_path(path)

        async def read_text(self, path: str) -> str:
            return await self._inner.read_text(path)

        async def write_text(self, path: str, content: str) -> None:
            await self._inner.write_text(path, content)

        async def exists(self, path: str) -> bool:
            return await self._inner.exists(path)

        async def list_dir(self, path: str) -> list[EnvironmentFileEntry]:
            return await self._inner.list_dir(path)

        async def mkdir(self, path: str) -> None:
            await self._inner.mkdir(path)

        async def remove(self, path: str) -> None:
            await self._inner.remove(path)

    runtime = EnvironmentFilesystemRuntime(TextOnlyEnvironment(), enable_attach_media="on")

    assert "attach_media" not in {tool.name for tool in runtime.tools}
    result = await runtime.call_tool("attach_media", {"source": "image.png"})
    assert result.is_error is True


@pytest.mark.asyncio
async def test_fake_environment_lists_direct_children() -> None:
    env = FakeEnvironment()
    env.files["/workspace/skills/alpha/SKILL.md"] = "alpha"
    env.files["/workspace/skills/beta/SKILL.md"] = "beta"
    env.files["/workspace/skills/readme.txt"] = "notes"

    entries = await env.list_dir("skills")

    assert entries == [
        EnvironmentFileEntry(path="/workspace/skills/alpha", name="alpha", kind="directory"),
        EnvironmentFileEntry(path="/workspace/skills/beta", name="beta", kind="directory"),
        EnvironmentFileEntry(path="/workspace/skills/readme.txt", name="readme.txt", kind="file"),
    ]


@pytest.mark.asyncio
async def test_environment_filesystem_runtime_applies_patch_to_remote_files() -> None:
    env = FakeEnvironment()
    env.files["/workspace/notes.txt"] = "one\ntwo\n"
    runtime = EnvironmentFilesystemRuntime(env, enable_read=True, enable_apply_patch=True)

    result = await runtime.call_tool(
        "apply_patch",
        {
            "input": (
                "*** Begin Patch\n*** Update File: notes.txt\n@@\n-one\n+ONE\n two\n*** End Patch\n"
            )
        },
    )

    assert result.is_error is False
    assert env.files["/workspace/notes.txt"] == "ONE\ntwo\n"
    assert "M notes.txt" in _text(result)


@pytest.mark.asyncio
async def test_environment_filesystem_runtime_move_removes_source_file() -> None:
    env = FakeEnvironment()
    env.files["/workspace/a.py"] = "print('hi')\n"
    runtime = EnvironmentFilesystemRuntime(env, enable_read=True, enable_apply_patch=True)

    result = await runtime.call_tool(
        "apply_patch",
        {
            "input": (
                "*** Begin Patch\n"
                "*** Update File: a.py\n"
                "*** Move to: b.py\n"
                "@@\n"
                "-print('hi')\n"
                "+print('hello')\n"
                "*** End Patch\n"
            )
        },
    )

    assert result.is_error is False
    assert env.files["/workspace/b.py"] == "print('hello')\n"
    assert "/workspace/a.py" not in env.files


@pytest.mark.asyncio
@pytest.mark.parametrize("destination", ["/workspace/same.txt", "nested/../same.txt"])
async def test_environment_patch_rejects_move_path_aliases(destination: str) -> None:
    class ResolvingEnvironment(FakeEnvironment):
        def __init__(self) -> None:
            super().__init__()
            self.reads: list[str] = []

        def resolve_path(self, path: str) -> str:
            return posixpath.normpath(super().resolve_path(path))

        async def read_text(self, path: str) -> str:
            self.reads.append(path)
            return await super().read_text(path)

    env = ResolvingEnvironment()
    env.files["/workspace/same.txt"] = "before\n"
    runtime = EnvironmentFilesystemRuntime(env, enable_read=True, enable_apply_patch=True)

    result = await runtime.call_tool(
        "apply_patch",
        {
            "input": (
                "*** Begin Patch\n"
                "*** Update File: same.txt\n"
                f"*** Move to: {destination}\n"
                "@@\n"
                "-before\n"
                "+after\n"
                "*** End Patch\n"
            )
        },
    )

    assert result.is_error is True
    assert "resolve to the same environment path /workspace/same.txt" in _text(result)
    assert env.reads == []
    assert env.files == {"/workspace/same.txt": "before\n"}


@pytest.mark.asyncio
async def test_environment_patch_allows_repeated_path_spelling() -> None:
    env = FakeEnvironment()
    env.files["/workspace/same.txt"] = "before\n"
    runtime = EnvironmentFilesystemRuntime(env, enable_read=True, enable_apply_patch=True)

    result = await runtime.call_tool(
        "apply_patch",
        {
            "input": (
                "*** Begin Patch\n"
                "*** Update File: same.txt\n"
                "@@\n"
                "-before\n"
                "+middle\n"
                "*** Update File: same.txt\n"
                "@@\n"
                "-middle\n"
                "+after\n"
                "*** End Patch\n"
            )
        },
    )

    assert result.is_error is False
    assert env.files["/workspace/same.txt"] == "after\n"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("initial", "operations", "expected"),
    [
        (
            {"a": "before\n"},
            "*** Delete File: a\n*** Add File: a\n+after\n",
            {"a": "after\n"},
        ),
        ({}, "*** Add File: a\n+before\n*** Delete File: a\n", {}),
        (
            {},
            "*** Add File: a\n+before\n*** Update File: a\n@@\n-before\n+after\n",
            {"a": "after\n"},
        ),
        (
            {"a": "before\n"},
            (
                "*** Update File: a\n*** Move to: b\n@@\n-before\n+after\n"
                "*** Add File: a\n+recreated\n"
            ),
            {"a": "recreated\n", "b": "after\n"},
        ),
        (
            {"a": "before\n"},
            (
                "*** Update File: a\n*** Move to: b\n@@\n-before\n+middle\n"
                "*** Update File: b\n*** Move to: c\n@@\n-middle\n+after\n"
            ),
            {"c": "after\n"},
        ),
        (
            {"a": "before\n", "b": "old destination\n"},
            (
                "*** Update File: a\n*** Move to: b\n@@\n-before\n+middle\n"
                "*** Update File: b\n*** Move to: a\n@@\n-middle\n+after\n"
            ),
            {"a": "after\n"},
        ),
        (
            {},
            (
                "*** Add File: a\n+before\n"
                "*** Update File: a\n*** Move to: b\n@@\n-before\n+after\n"
                "*** Delete File: b\n"
            ),
            {},
        ),
    ],
    ids=[
        "delete-add",
        "add-delete",
        "add-update",
        "move-recreate",
        "move-chain",
        "move-back",
        "add-move-delete",
    ],
)
async def test_environment_patch_syncs_ordered_final_state(
    initial: dict[str, str], operations: str, expected: dict[str, str]
) -> None:
    class StrictRemoveEnvironment(FakeEnvironment):
        async def remove(self, path: str) -> None:
            if not await self.exists(path):
                raise FileNotFoundError(path)
            await super().remove(path)

    env = StrictRemoveEnvironment()
    env.files = {f"/workspace/{path}": content for path, content in initial.items()}
    runtime = EnvironmentFilesystemRuntime(env, enable_read=True, enable_apply_patch=True)

    result = await runtime.call_tool(
        "apply_patch", {"input": f"*** Begin Patch\n{operations}*** End Patch\n"}
    )

    assert result.is_error is False
    assert env.files == {f"/workspace/{path}": content for path, content in expected.items()}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation",
    ["*** Delete File: a\n", "*** Update File: a\n@@\n-before\n+after\n"],
)
async def test_environment_patch_does_not_reload_deleted_input(operation: str) -> None:
    env = FakeEnvironment()
    env.files["/workspace/a"] = "before\n"
    runtime = EnvironmentFilesystemRuntime(env, enable_read=True, enable_apply_patch=True)

    result = await runtime.call_tool(
        "apply_patch",
        {"input": f"*** Begin Patch\n*** Delete File: a\n{operation}*** End Patch\n"},
    )

    assert result.is_error is True
    assert env.files == {"/workspace/a": "before\n"}
    assert env.removed == []


@pytest.mark.asyncio
async def test_environment_patch_staging_confines_paths_and_preserves_path_identity() -> None:
    with tempfile.NamedTemporaryFile() as canary_file:
        canary = Path(canary_file.name)
        canary.write_text("unchanged\n", encoding="utf-8")
        traversal_path = f"../{canary.name}"
        env = FakeEnvironment()
        env.files[f"/workspace/{traversal_path}"] = "remote\n"
        env.files["/workspace/../source.txt"] = "before\n"
        env.files["/workspace/../deleted.txt"] = "delete\n"
        runtime = EnvironmentFilesystemRuntime(env, enable_read=True, enable_apply_patch=True)

        result = await runtime.call_tool(
            "apply_patch",
            {
                "input": (
                    "*** Begin Patch\n"
                    f"*** Update File: {traversal_path}\n"
                    "@@\n"
                    "-remote\n"
                    "+updated\n"
                    "*** Add File: ../added.txt\n"
                    "+added\n"
                    "*** Update File: ../source.txt\n"
                    "*** Move to: ../moved.txt\n"
                    "@@\n"
                    "-before\n"
                    "+after\n"
                    "*** Delete File: ../deleted.txt\n"
                    "*** Add File: same.txt\n"
                    "+relative\n"
                    "*** Add File: /same.txt\n"
                    "+absolute\n"
                    "*** End Patch\n"
                )
            },
        )

        assert result.is_error is False
        assert canary.read_text(encoding="utf-8") == "unchanged\n"
        assert env.files[f"/workspace/{traversal_path}"] == "updated\n"
        assert env.files["/workspace/../added.txt"] == "added\n"
        assert env.files["/workspace/../moved.txt"] == "after\n"
        assert "/workspace/../source.txt" not in env.files
        assert "/workspace/../deleted.txt" not in env.files
        assert env.files["/workspace/same.txt"] == "relative\n"
        assert env.files["/same.txt"] == "absolute\n"


@pytest.mark.asyncio
async def test_environment_filesystem_runtime_reports_edit_write_failure() -> None:
    class FailingWriteEnvironment(FakeEnvironment):
        async def write_text(self, path: str, content: str) -> None:
            del path, content
            raise OSError("disk full")

    env = FailingWriteEnvironment()
    env.files["/workspace/notes.txt"] = "hello world\n"
    runtime = EnvironmentFilesystemRuntime(env, enable_edit_file=True)

    result = await runtime.call_tool(
        "edit_file",
        {"path": "notes.txt", "old_string": "world", "new_string": "there"},
    )

    assert result.is_error is True
    assert _text(result) == "Error writing file: disk full"


@pytest.mark.asyncio
async def test_environment_filesystem_runtime_creates_missing_file_with_edit_file() -> None:
    env = FakeEnvironment()
    runtime = EnvironmentFilesystemRuntime(env, enable_edit_file=True)

    result = await runtime.call_tool(
        "edit_file",
        {"path": "nested/created.txt", "new_string": "created\n"},
    )

    assert result.is_error is False
    assert env.files["/workspace/nested/created.txt"] == "created\n"
    assert '"created": true' in _text(result)


@pytest.mark.asyncio
async def test_mcp_agent_routes_file_tools_to_injected_execution_environment() -> None:
    env = FakeEnvironment()
    env.files["/workspace/remote.txt"] = "remote file\n"
    config = AgentConfig(
        name="test",
        instruction="Instruction",
        servers=[],
        shell=True,
        model="gpt-5.4",
    )
    agent = McpAgent(config=config, context=Context(), shell_environment=env)

    tool_names = {tool.name for tool in (await agent.list_tools()).tools}
    assert "bash" in tool_names
    assert "process" in tool_names
    assert "read_text_file" in tool_names
    assert "apply_patch" in tool_names

    read = await agent.call_tool("read_text_file", {"path": "remote.txt"})
    shell = await agent.call_tool("bash", {"command": "pwd"})

    assert read.is_error is False
    assert _text(read) == "remote file\n"
    assert shell.is_error is False
    assert env.requests[-1].command == "pwd"

    await agent._aggregator.close()


@pytest.mark.asyncio
async def test_mcp_agent_does_not_expose_host_file_tools_for_shell_only_environment() -> None:
    env = ShellOnlyEnvironment()
    config = AgentConfig(
        name="test",
        instruction="Instruction",
        servers=[],
        shell=True,
        model="gpt-5.4",
    )
    agent = McpAgent(config=config, context=Context(), shell_environment=env)

    tool_names = {tool.name for tool in (await agent.list_tools()).tools}

    assert "bash" in tool_names
    assert "process" in tool_names
    assert "read_text_file" not in tool_names
    assert "write_text_file" not in tool_names
    assert "apply_patch" not in tool_names
    assert "edit_file" not in tool_names
    assert "attach_media" not in tool_names

    await agent._aggregator.close()


@pytest.mark.asyncio
async def test_mcp_agent_stages_media_from_injected_execution_environment() -> None:
    env = FakeEnvironment()
    env.binary_files["/workspace/image.png"] = _PNG_BYTES
    config = AgentConfig(
        name="test",
        instruction="Instruction",
        servers=[],
        shell=True,
        model="gpt-5.4",
    )
    context = Context(config=Settings(shell_execution=ShellSettings(enable_attach_media="on")))
    agent = McpAgent(config=config, context=context, shell_environment=env)

    tool_names = {tool.name for tool in (await agent.list_tools()).tools}
    result = await agent.call_tool(
        "attach_media",
        {"source": "image.png", "mime_type": "image/png"},
    )
    pending = agent._consume_pending_media_attachments()

    assert "attach_media" in tool_names
    assert result.is_error is False
    assert len(pending) == 1
    assert isinstance(pending[0], ImageContent)

    await agent._aggregator.close()


@pytest.mark.asyncio
async def test_mcp_agent_uses_local_environment_filesystem_cwd(
    tmp_path: Path,
) -> None:
    (tmp_path / "local.txt").write_text("from local environment\n", encoding="utf-8")
    env = LocalEnvironment(logger=logging.getLogger("test-local-env"), working_directory=tmp_path)
    config = AgentConfig(
        name="test",
        instruction="Instruction",
        servers=[],
        shell=True,
        model="gpt-5.4",
    )
    context = Context(config=Settings(shell_execution=ShellSettings(enable_attach_media="on")))
    agent = McpAgent(config=config, context=context, shell_environment=env)

    tool_names = {tool.name for tool in (await agent.list_tools()).tools}
    result = await agent.call_tool("read_text_file", {"path": "local.txt"})

    assert "read_text_file" in tool_names
    assert "attach_media" in tool_names
    assert result.is_error is False
    assert _text(result) == "from local environment\n"

    await agent._aggregator.close()


@pytest.mark.asyncio
async def test_mcp_agent_reads_environment_skills_with_environment_read_tool() -> None:
    skill_markdown = "---\nname: alpha\ndescription: Alpha skill\n---\nUse alpha.\n"
    manifest_path = "/workspace/.fast-agent/skills/alpha/SKILL.md"
    env = FakeEnvironment()
    env.files[manifest_path] = skill_markdown
    manifest, error = SkillRegistry.parse_manifest_text(skill_markdown, path=Path(manifest_path))
    assert error is None and manifest is not None

    config = AgentConfig(
        name="test",
        instruction="Skills:\n{{agentSkills}}",
        servers=[],
        shell=True,
        skills=Path(manifest_path).parent,
    )
    config.skill_manifests = [manifest]
    agent = McpAgent(config=config, context=Context(), shell_environment=env)

    tool_names = {tool.name for tool in (await agent.list_tools()).tools}

    # Environment-discovered skill paths are readable by the environment
    # read_text_file tool, so no host-side read_skill fallback is advertised.
    assert "read_text_file" in tool_names
    assert READ_SKILL_TOOL_NAME not in tool_names
    assert agent.skill_read_access == TOOL_FILE_READS

    read = await agent.call_tool("read_text_file", {"path": str(manifest.path)})
    assert read.is_error is False
    assert "Use alpha." in _text(read)

    await agent._aggregator.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ["first\nsecond\n", "first\r\nsecond\r\n", "first\rsecond\r"])
async def test_local_environment_write_text_preserves_newlines(
    tmp_path: Path, content: str
) -> None:
    env = LocalEnvironment(logger=logging.getLogger("test-local-env"), working_directory=tmp_path)
    target = tmp_path / "line-endings.txt"

    await env.write_text(str(target), content)

    assert target.read_bytes() == content.encode("utf-8")


@pytest.mark.asyncio
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
async def test_environment_filesystem_runtime_edit_file_preserves_newlines(
    newline: str,
) -> None:
    env = FakeEnvironment()
    path = "/workspace/sample.txt"
    env.files[path] = f"first{newline}second{newline}third{newline}"
    runtime = EnvironmentFilesystemRuntime(env, enable_edit_file=True)

    result = await runtime.edit_file(
        {
            "path": path,
            "old_string": "second",
            "new_string": "SECOND",
        }
    )

    assert result.is_error is False
    assert env.files[path] == f"first{newline}SECOND{newline}third{newline}"


@pytest.mark.asyncio
async def test_local_environment_edit_file_and_apply_patch_preserve_crlf_bytes(
    tmp_path: Path,
) -> None:
    env = LocalEnvironment(logger=logging.getLogger("test-local-crlf"), working_directory=tmp_path)
    target = tmp_path / "crlf.txt"
    target.write_bytes(b"first\r\nsecond\r\nthird\r\n")
    runtime = EnvironmentFilesystemRuntime(
        env,
        enable_edit_file=True,
        enable_apply_patch=True,
    )

    edit_res = await runtime.edit_file(
        {
            "path": "crlf.txt",
            "old_string": "second",
            "new_string": "SECOND",
        }
    )
    assert edit_res.is_error is False
    assert target.read_bytes() == b"first\r\nSECOND\r\nthird\r\n"

    patch = "*** Begin Patch\n*** Update File: crlf.txt\n@@\n-SECOND\n+PATCHED\n*** End Patch\n"
    patch_res = await runtime.apply_patch({"input": patch})
    assert patch_res.is_error is False
    # Untouched CRLF lines survive both LocalEnvironment.read_text and _sync_patch_outputs.
    assert target.read_bytes() == b"first\r\nPATCHED\nthird\r\n"


@pytest.mark.asyncio
async def test_local_environment_create_only(tmp_path: Path) -> None:
    env = LocalEnvironment(logger=logging.getLogger("test-local-env"), working_directory=tmp_path)
    runtime = EnvironmentFilesystemRuntime(env)
    args = {"path": "sub/demo", "content": "", "overwrite": False}
    assert not (await runtime.call_tool("write_text_file", args)).is_error
    result = await runtime.call_tool("write_text_file", {**args, "content": "changed"})
    assert result.is_error
    assert (tmp_path / "sub/demo").read_bytes() == b""


@pytest.mark.asyncio
async def test_unsupported_environment_rejects_create_only() -> None:
    env = FakeEnvironment()
    runtime = EnvironmentFilesystemRuntime(env)
    tool = next(t for t in runtime.tools if t.name == "write_text_file")
    assert "overwrite" not in tool.input_schema["properties"]
    result = await runtime.call_tool(
        "write_text_file", {"path": "demo", "content": "x", "overwrite": False}
    )
    assert result.is_error
    assert "/workspace/demo" not in env.files
