"""The offline demo collector preserves only verified, trial-relative media."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
from runpy import run_path

import pytest
from mcp_types import CallToolResult, ImageContent

from fast_agent import trace
from fast_agent.mcp.prompt import Prompt
from fast_agent.trace.writer import journal_path

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

collect = run_path(str(Path(__file__).resolve().parents[4] / "docs/atif-v2-demo/reproduce.py"))[
    "collect"
]


def _image(data: bytes) -> ImageContent:
    return ImageContent(data=base64.b64encode(data).decode(), mime_type="image/png")


def _blob(data: bytes) -> Path:
    digest = hashlib.sha256(data).hexdigest()
    return Path("blobs", "sha256", digest[:2], digest)


async def test_collect_preserves_worker_relative_blobs_and_journal_only_receipts(
    tmp_path: Path,
) -> None:
    source, bundle = tmp_path / "source", tmp_path / "bundle"
    root = source / "root.atif.jsonl"
    async with trace.capture_run(root):
        trace.input_message(Prompt.user(_image(b"root image")))

    worker_dir = Path("root.children")
    worker = source / worker_dir / "worker.atif.jsonl"
    async with trace.capture_run(worker):
        trace.input_message("Look up the example tile.")
        with trace.action("outer", "lookup"):
            with trace.action("nested", "tile") as received:
                received(
                    CallToolResult(
                        content=[_image(b"worker tile")],
                        # Tool JSON can resemble a media part; it is not an ATIF reference.
                        structured_content={"type": "image", "source": {"uri": "../not-a-blob"}},
                    )
                )
    worker.unlink()  # Exercise a dependency present only in the journal.
    unused = source / worker_dir / _blob(b"unreferenced")
    unused.parent.mkdir(exist_ok=True)
    unused.write_bytes(b"unreferenced")

    collect(source, bundle)

    assert {p.relative_to(bundle) for p in bundle.rglob("*") if p.is_file()} == {
        Path(root.name),
        Path(journal_path(root).name),
        worker_dir / journal_path(worker).name,
        _blob(b"root image"),
        worker_dir / _blob(b"worker tile"),
    }
    assert (bundle / _blob(b"root image")).read_bytes() == b"root image"
    assert (bundle / worker_dir / _blob(b"worker tile")).read_bytes() == b"worker tile"
    assert (bundle / worker_dir / journal_path(worker).name).read_bytes() == (
        journal_path(worker).read_bytes()
    )


@pytest.mark.parametrize("fault", ["missing", "length", "digest", "symlink", "traversal"])
async def test_collect_does_not_publish_with_an_invalid_blob(tmp_path: Path, fault: str) -> None:
    source, bundle = tmp_path / "source", tmp_path / "bundle"
    output = source / "trace.atif.jsonl"
    data = b"retained"
    async with trace.capture_run(output):
        trace.input_message(Prompt.user(_image(data)))

    relative = _blob(data)
    blob = source / relative
    if fault == "missing":
        blob.unlink()
    elif fault == "length":
        blob.write_bytes(data + b"x")
    elif fault == "digest":
        blob.write_bytes(b"x" * len(data))
    elif fault == "symlink":
        sibling = tmp_path / "outside"
        sibling.write_bytes(data)
        blob.unlink()
        blob.symlink_to(sibling)
    else:
        output.write_text(output.read_text().replace(relative.as_posix(), "../outside"))

    with pytest.raises((FileNotFoundError, ValueError), match="ATIF|No such file"):
        collect(source, bundle)
    assert not bundle.exists()
