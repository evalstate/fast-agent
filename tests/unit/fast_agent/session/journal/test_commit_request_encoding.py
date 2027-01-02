"""A live operation keeps the canonical identity that recovery verifies."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

from fast_agent.session.journal import local, packing, wire
from fast_agent.session.journal.projection import Conflict
from fast_agent.session.journal.records import (
    Batch,
    Initialized,
    Root,
    SnapshotBootstrap,
    SnapshotSource,
    Titled,
)
from fast_agent.session.journal.storage import Journal

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="local POSIX journal"),
]


async def test_live_identity_uses_revalidated_records(tmp_path: Path) -> None:
    # Bypass normal field validation the way an unchecked model copy can.
    bootstrap = SnapshotBootstrap(model="unit-model")
    unchecked = bootstrap.model_copy(update={"model": "unit-model?secret=not-a-route"})
    init = Initialized(
        agent="a",
        revision="seed",
        root=Root(),
        source=SnapshotSource(version=8, stripped_helpers=True, bootstrap=unchecked),
    )
    title = Titled(title='café\n",\\\x00')
    async with Journal.create(tmp_path) as writer:
        batch = Batch(instance=writer.view.instance, operation='op\n"重試', events=(init, title))
        canonical = Batch.model_validate_json(batch.encoded())
        assert canonical != batch

        assert await writer.commit(batch) == 1
        assert await writer.commit(canonical) == 1
        with pytest.raises(Conflict, match="operation ID reused"):
            await writer.commit(batch)

        manifest = writer.snapshot.manifest
        assert manifest.tip is not None
        segment = (writer.snapshot.path / "journal" / packing.filename(manifest.tip)).read_bytes()
        _, recovered, fingerprint = wire.decode(manifest, manifest.tip, segment)
        assert recovered == canonical
        assert fingerprint == canonical.fingerprint()
        assert local.recover(writer.snapshot.path, use_checkpoint=False).view == writer.view


async def test_revalidation_rejects_unchecked_records_before_publication(tmp_path: Path) -> None:
    async with Journal.create(tmp_path) as writer:
        event = Titled(title="valid")
        unchecked = event.model_copy(update={"title": "x" * 4097})
        batch = Batch(instance=writer.view.instance, events=(unchecked,))
        with pytest.raises(Conflict, match="at most 4096 characters"):
            await writer.commit(batch)
        assert writer.view.sequence == 0
        assert not list((writer.snapshot.path / "journal").iterdir())

        valid = batch.model_copy(update={"events": (event,)})
        assert await writer.commit(valid) == 1
        noop = valid.model_copy(update={"operation": "no-op"})
        assert await writer.commit(noop) == 1
        assert await writer.commit(noop) == 1
        with pytest.raises(Conflict, match="operation ID reused"):
            await writer.commit(noop.model_copy(update={"events": (Titled(title="other"),)}))
