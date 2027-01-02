"""Canonical JSONL is stricter than a JSON array of records."""

from __future__ import annotations

from hashlib import sha256

import pytest

from fast_agent.session.journal import wire
from fast_agent.session.journal.projection import Conflict, Projection
from fast_agent.session.journal.records import Batch, Initialized, Ref, Root, Titled


def test_decode_preserves_operation_identity() -> None:
    manifest = wire.Manifest.empty("a" * 32)
    batch = Batch(
        instance=manifest.instance,
        operation='重試,"\\\n\x00',
        events=(
            Initialized(agent="a", revision="base", root=Root(messages=(Ref.of(b"data"),))),
            Titled(title='A,B\n"café"'),
        ),
    )
    manifest, data = wire.encode(manifest, "b" * 32, batch)
    assert manifest.tip is not None
    previous, decoded, digest = wire.decode(manifest, manifest.tip, data)
    assert previous is None
    assert decoded == batch
    assert digest == batch.fingerprint()
    view = Projection(manifest.instance).extend_verified([(decoded, digest)])
    assert view.published(batch) == 1
    with pytest.raises(Conflict, match="operation ID reused"):
        view.apply(decoded.model_copy(update={"events": (Titled(title="changed"),)}))


def test_decode_requires_individually_canonical_records() -> None:
    manifest = wire.Manifest.empty("a" * 32)
    events = (Titled(title="one,two"), Titled(title="three"))
    batch = Batch(instance=manifest.instance, events=events)
    manifest, data = wire.encode(manifest, "b" * 32, batch)
    assert manifest.tip is not None
    header, first, second, _ = data.split(b"\n")
    for body in (
        first + b" \n" + second + b"\n",
        first + b"\n" + second + b"extra\n",
        first + b"\n" + second,
        first + b"\n\n",
        first + b",\n" + second + b"\n",
        # Rejoining these lines with a comma would reconstruct the exact original array.
        first.replace(b"one,two", b"one\ntwo") + b"," + second + b"\n",
        first.replace(b",", b"\n", 1) + b"," + second + b"\n",
    ):
        damaged = header + b"\n" + body
        tip = manifest.tip.model_copy(update={"segment": Ref.of(damaged)})
        with pytest.raises(ValueError):
            wire.decode(manifest.model_copy(update={"tip": tip}), tip, damaged)


def test_noncanonical_record_is_rejected_even_if_its_bytes_were_hashed() -> None:
    manifest = wire.Manifest.empty("a" * 32)
    event = Titled(title="one")
    batch = Batch(instance=manifest.instance, events=(event,))
    manifest, data = wire.encode(manifest, "b" * 32, batch)
    assert manifest.tip is not None
    canonical = event.encoded()
    padded = canonical + b" "
    raw_digest = sha256(batch.encoded().replace(canonical, padded)).hexdigest().encode()
    damaged = data.replace(canonical, padded).replace(
        batch.fingerprint().hex().encode(), raw_digest
    )
    tip = manifest.tip.model_copy(update={"segment": Ref.of(damaged)})
    with pytest.raises(ValueError, match="noncanonical journal record"):
        wire.decode(manifest.model_copy(update={"tip": tip}), tip, damaged)
