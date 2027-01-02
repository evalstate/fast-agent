"""In-memory journal payload tests. No prompts, resources or sessions are loaded."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest
from mcp_types import (
    AudioContent,
    BlobResourceContents,
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    EmbeddedResource,
    ImageContent,
    ResourceLink,
    TextContent,
)

from fast_agent.constants import (
    FAST_AGENT_COMPACTION_CHANNEL,
    FAST_AGENT_PTC_CALLS,
    FAST_AGENT_USAGE,
)
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.mcp.tool_result_metadata import ProcessPreviewResult, set_tool_result_media_preview
from fast_agent.ptc.transcript import SandboxResult
from fast_agent.session.journal import messages, wire
from fast_agent.session.journal.messages import decode_messages, encode_messages
from fast_agent.session.journal.records import Ref
from fast_agent.types.llm_stop_reason import LlmStopReason


class _Objects(dict[Ref, bytes]):
    def put(self, data: bytes) -> Ref:
        ref = Ref.of(data)
        self[ref] = data
        return ref


def _prompt(text: str) -> PromptMessageExtended:
    return PromptMessageExtended(role="user", content=[TextContent(text=text)])


def test_rich_history_is_detached_ordered_and_inert() -> None:
    calls = {
        name: CallToolRequest(
            params=CallToolRequestParams(
                name=name, arguments={"b": [None, 2.5], "a": False}, meta={"vendor/id": name}
            )
        )
        for name in ("z", "a")
    }
    messages = [
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(text=""), TextContent(text="λ\n{{literal}}")],
            tool_calls=calls,
            channels={
                "vendor/raw": [AudioContent(data="/wA=", mime_type="audio/wav")],
                FAST_AGENT_USAGE: [TextContent(text='{"turn":{"model":"unknown","tokens":7}}')],
            },
            stop_reason=LlmStopReason.TOOL_USE,
            phase="commentary",
            timestamp=datetime(2026, 1, 1, 12, 1, 2, 345678, tzinfo=UTC),
        ),
        PromptMessageExtended(
            role="user",
            tool_results={
                "z": CallToolResult(
                    content=[
                        ImageContent(data="AAE=", mime_type="image/png"),
                        EmbeddedResource(
                            resource=BlobResourceContents(uri="file:///inert", blob="/wA=")
                        ),
                        ResourceLink(uri="https://inert.invalid/", name="remote"),
                    ],
                    structured_content=[{"answer": 0}, None],
                    meta={"vendor/replay": {"retained": True}},
                ),
                "a": CallToolResult(content=[], is_error=True),
            },
        ),
        PromptMessageExtended(
            role="user",
            is_template=True,
            channels={
                FAST_AGENT_COMPACTION_CHANNEL: [TextContent(text='{"messages_compacted":2}')]
            },
        ),
    ]
    objects = _Objects()
    refs = encode_messages(messages, objects.put)
    restored = decode_messages(refs, objects.__getitem__)
    assert restored == messages
    assert list(restored[0].tool_calls or {}) == ["z", "a"]
    assert list(restored[1].tool_results or {}) == ["z", "a"]
    assert list(restored[0].channels or {}) == ["vendor/raw", FAST_AGENT_USAGE]
    assert encode_messages(restored, objects.put) == refs
    messages[0].content.clear()
    assert decode_messages(refs, objects.__getitem__) == restored


def test_private_sandbox_state_stays_outside_messages_even_with_reused_call_ids() -> None:
    history = []
    for index in range(9):
        result = SandboxResult(
            content=[TextContent(text="printed\nresult")],
            section_lengths=(7, 6),
            meta={FAST_AGENT_PTC_CALLS: [{"id": "child", "tool": "lookup"}]},
        )
        result.remember([("child", f"private-{index}", None)])
        history.append(PromptMessageExtended(role="user", tool_results={"sb": result}))

    objects = _Objects()
    first, last = encode_messages(history, objects.put)
    restored = decode_messages((first, last), objects.__getitem__)
    assert restored == history
    assert restored[-1].tool_results
    saved = restored[-1].tool_results["sb"]
    assert isinstance(saved, SandboxResult)
    assert saved.output_sections() == ["printed", "result"]
    assert saved.transcript["child"].text == "private-8"
    assert "private" not in saved.model_dump_json()
    payload = json.loads(objects[last])
    assert "private" not in json.dumps(payload["messages"])
    assert "private-8" in json.dumps(payload["metadata"])

    # v8 tolerates damage to display metadata. A journal object may not.
    corrupt = objects.put(objects[last].replace(b'"private-8"', b"false"))
    with pytest.raises(ValueError):
        decode_messages([corrupt], objects.__getitem__)


def test_preview_data_but_not_live_budget_exemption_survives() -> None:
    objects = _Objects()
    result = ProcessPreviewResult(content=[TextContent(text="staged")])
    set_tool_result_media_preview(result, [ImageContent(data="AP8=", mime_type="image/png")])
    message = PromptMessageExtended(role="user", tool_results={"id": result})
    refs = encode_messages([message], objects.put)
    (restored,) = decode_messages(refs, objects.__getitem__)
    assert restored.tool_results
    saved = restored.tool_results["id"]
    assert type(saved) is CallToolResult
    assert "AP8=" in saved.model_dump_json()


def test_append_reuses_complete_chunks_or_accepts_independent_short_tails() -> None:
    objects = _Objects()
    assert encode_messages([], objects.put) == ()
    assert decode_messages((), objects.__getitem__) == []
    assert not objects

    history = [_prompt(str(i)) for i in range(17)]
    before = encode_messages(history[:9], objects.put)
    after = encode_messages(history, objects.put)
    assert before[0] == after[0]
    assert before[1] != after[1]
    assert [len(decode_messages([ref], objects.__getitem__)) for ref in after] == [8, 8, 1]

    # A caller with an existing root need only encode its new suffix. Repeated
    # refs and an unfinished chunk in the middle must survive in root order.
    suffix = encode_messages(history[9:], objects.put)
    appended = before + suffix + before
    assert decode_messages(appended, objects.__getitem__) == history + history[:9]


@pytest.mark.parametrize("count", [7, 8, 9])
def test_appended_history_matches_fresh_capture_across_chunk_boundaries(count: int) -> None:
    checks = messages.MessageChecks()
    history = [_prompt(str(i)) for i in range(count)]
    base = checks.capture(history)
    assert checks.matches(base, history)
    history.extend([_prompt("new"), _prompt("reply")])
    appended = checks.extend(base, count, history)
    assert appended.refs == encode_messages(history, Ref.of)
    assert checks.matches(appended, history)
    # Losing every comparison copy must neither invent an edit nor hide one.
    fresh = messages.MessageChecks()
    assert fresh.matches(appended, history)
    history[count - 1].add_text("edited")
    assert not checks.matches(appended, history)
    assert not messages.MessageChecks().matches(appended, history)


def test_oversize_working_set_does_not_displace_every_warm_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checks = messages.MessageChecks()
    history = [_prompt(str(i) + "λ" * (128 * 1024)) for i in range(18)]
    stamp = checks.capture(history)
    loads = 0
    load = messages._load

    def count(data: bytes) -> list[PromptMessageExtended]:
        nonlocal loads
        loads += 1
        return load(data)

    monkeypatch.setattr(messages, "_load", count)
    for _ in range(2):
        loads = 0
        assert checks.matches(stamp, history)
        assert 0 < loads < len(stamp.refs) // 2
    history[-1].add_text("new")
    assert not checks.matches(stamp, history)


def test_oversized_chunk_does_not_force_repacking_the_suffix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    history = [_prompt("x" * 600_000), *[_prompt(str(i)) for i in range(24)]]
    checks = messages.MessageChecks()
    stamp = checks.capture(history)
    dump = messages._dump
    singles = []

    def count(batch: list[PromptMessageExtended]) -> bytes:
        if len(batch) == 1:
            singles.append(batch[0].first_text())
        return dump(batch)

    monkeypatch.setattr(messages, "_dump", count)
    assert checks.matches(stamp, history)
    assert singles == [history[0].first_text()]


@pytest.mark.parametrize("initial, edit", [(None, float("nan")), (True, 1)])
def test_evicted_comparisons_do_not_hide_json_edits(initial: bool | None, edit: float) -> None:
    payload = {"item": initial}
    output = CallToolResult(content=[], structured_content={"nested": payload})
    history = [PromptMessageExtended(role="user", tool_results={"id": output})]
    stamp = messages.MessageChecks().capture(history)
    output.structured_content = {"nested": {"item": edit}}
    if initial is None:
        with pytest.raises(ValueError):
            messages.MessageChecks().matches(stamp, history)
    else:
        assert not messages.MessageChecks().matches(stamp, history)


def test_byte_limit_counts_utf8_and_allows_only_one_large_message() -> None:
    objects = _Objects()
    medium = _prompt("λ" * (128 * 1024))
    large = _prompt("x" * (600 * 1024))
    history = [medium, medium, large, _prompt("tail")]
    refs = encode_messages(history, objects.put)
    assert len(refs) == 4
    assert decode_messages(refs, objects.__getitem__) == history

    chunk = json.loads(objects[refs[0]])
    chunk["messages"].append(chunk["messages"][0])
    oversized = objects.put(json.dumps(chunk, ensure_ascii=False, separators=(",", ":")).encode())
    with pytest.raises(ValueError, match="oversized"):
        decode_messages([oversized], objects.__getitem__)


@pytest.mark.parametrize("kind", ["structured", "private_sandbox"])
def test_large_rich_messages_do_not_serialize_an_oversized_batch(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    # Small ceiling, with UTF-8 and escaped characters to exercise serialized
    # byte sizes. Every record fits alone, but no pair fits the object limit.
    limit = 16 * 1024
    monkeypatch.setattr(wire, "MAX_OBJECT", limit)
    history = []
    for i in range(4):
        payload = ('λ\n"' * 2048) + str(i)
        result: CallToolResult
        if kind == "private_sandbox":
            sandbox = SandboxResult(
                content=[TextContent(text="aa\nbb")],
                section_lengths=(2, 2),
                meta={FAST_AGENT_PTC_CALLS: [{"id": "child", "tool": "lookup"}]},
            )
            sandbox.remember([("child", payload, None)])
            result = sandbox
        else:
            result = CallToolResult(content=[], structured_content={"nested": {"data": payload}})
        history.append(PromptMessageExtended(role="user", tool_results={"id": result}))

    dump = messages._dump

    def bounded(batch: list[PromptMessageExtended]) -> bytes:
        data = dump(batch)
        if len(batch) > 1:
            assert len(data) <= limit, "oversized transient buffer before splitting the batch"
        return data

    monkeypatch.setattr(messages, "_dump", bounded)
    objects = _Objects()
    refs = encode_messages(history, objects.put)
    assert len(refs) == len(history)
    assert all(limit // 2 < ref.size <= limit for ref in refs)
    assert decode_messages(refs, objects.__getitem__) == history


def test_single_message_including_envelope_must_fit_object(monkeypatch: pytest.MonkeyPatch) -> None:
    objects = _Objects()
    history = [_prompt("x")]
    (ref,) = encode_messages(history, objects.put)
    monkeypatch.setattr(wire, "MAX_OBJECT", ref.size - 1)
    with pytest.raises(ValueError, match="oversized"):
        encode_messages(history, objects.put)
    with pytest.raises(ValueError):
        decode_messages([ref], objects.__getitem__)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        (b'"version":1', b'"version":2'),
        (b'"version":1', b'"version":true'),
        (b'"version":1', b'"version":2,"version":1'),
        (b'"role":"user"', b'"role":"unknown"'),
        (b'"is_template":false', b'"is_template":0'),
        (b'"text":"hello"', b'"text":"hello","unknown":null'),
        (b'"channels":null', b'"channels":{"bad":[42]}'),
    ],
)
def test_bad_chunk_rejects_entire_history(field: bytes, bad: bytes) -> None:
    objects = _Objects()
    (ref,) = encode_messages([_prompt("hello")], objects.put)
    malformed = objects.put(objects[ref].replace(field, bad))
    with pytest.raises(ValueError):
        decode_messages([ref, malformed], objects.__getitem__)


@pytest.mark.parametrize("count", [0, 9])
def test_corrupt_message_count(count: int) -> None:
    data = (
        b'{"version":1,"messages":['
        + b",".join([_prompt("x").model_dump_json().encode()] * count)
        + b"]}"
    )
    with pytest.raises(ValueError):
        decode_messages([Ref.of(data)], lambda _: data)


@pytest.mark.parametrize("update", [{"future_field": True}, {"role": "invalid"}])
def test_unvalidated_message_updates_cannot_be_silently_dropped(update: dict) -> None:
    message = _prompt("hello").model_copy(update=update)
    with pytest.raises(ValueError):
        encode_messages([message], Ref.of)


@pytest.mark.parametrize("value", [float("nan"), b"would become text", {1: "not a JSON key"}])
def test_lossy_tool_result_is_not_admitted(value: object) -> None:
    objects = _Objects()
    result = CallToolResult(content=[], structured_content=value)
    message = PromptMessageExtended(role="user", tool_results={"id": result})
    with pytest.raises(ValueError):
        encode_messages([message], objects.put)
    assert not objects
