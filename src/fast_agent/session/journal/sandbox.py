"""Versioned PTC objects for one journal revision. Only installation touches an agent."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from fast_agent.ptc import store as ptc
from fast_agent.ptc.catalog import PtcBindings, PtcNameLedger
from fast_agent.ptc.session_helpers import HelperCheckpoint
from fast_agent.ptc.store import SandboxStore
from fast_agent.session.ptc_checkpoint import HelperScope

from .records import Ref, Root, Value, _Frozen

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from fast_agent.agents.mcp_agent import McpAgent


@dataclass(frozen=True, slots=True)
class SandboxScope:
    workspace: Path
    directory: Path
    agent: str
    instance: str
    revision: str
    create_key: bool = True

    def helpers(self) -> HelperScope:
        # Opaque IDs can contain delimiters. Keep the v8 paths and give this
        # protocol its own realm, with an unambiguous tuple in the agent slot.
        identity = json.dumps([self.agent, self.instance, self.revision])
        return HelperScope(
            self.workspace,
            self.directory,
            "journal-v9:ptc-v1:" + identity,
            create_key=self.create_key,
        )


class _Bindings(_Frozen):
    version: Literal[1] = 1
    bindings: PtcBindings


def _object(kind: str, packed: str) -> bytes:
    # Preserve the store's tagged representation and dictionary insertion order.
    return f'{{"version":1,"{kind}":{packed}}}'.encode()


def encode_sandbox(
    store: SandboxStore | None,
    bindings: PtcBindings | None,
    scope: SandboxScope,
    put: Callable[[bytes], Ref],
) -> Root:
    """Capture a trusted live store or a verified fork source, not a raw import."""
    return capture_sandbox(store, bindings, put).bind(scope, put)


@dataclass(frozen=True, slots=True)
class CapturedSandbox:
    root: Root
    functions: str | None = field(repr=False)

    def bind(self, scope: SandboxScope, put: Callable[[bytes], Ref]) -> Root:
        if self.functions is None:
            return self.root
        sealed = scope.helpers().seal('{"version":1}', self.functions)
        registry = put(sealed.encode()) if sealed is not None else "unavailable"
        return self.root.model_copy(update={"registry": registry})


def capture_sandbox(
    store: SandboxStore | None, bindings: PtcBindings | None, put: Callable[[bytes], Ref]
) -> CapturedSandbox:
    """Freeze values and definitions together before waiting for the save slot or reading a key."""
    intent = put(_Bindings(bindings=bindings).model_dump_json().encode()) if bindings else None
    if store is None:
        return CapturedSandbox(Root(bindings=intent), None)

    index = store.helpers.checkpoint()
    root = Root(
        values=tuple(
            Value(
                key=key,
                data=put(_object("value", value.encoded)),
                automatic=key in store._auto_keys,
            )
            for key, value in store._values.items()
        ),
        output_index=store._last_output_index,
        helper_index=put(_object("helper_index", ptc._dumps(index))) if index else None,
        bindings=intent,
    )
    return CapturedSandbox(root, store.function_state)


class SandboxPolicyError(ValueError):
    """A saved sandbox needs capabilities the current host does not provide."""


@dataclass(frozen=True, slots=True)
class SandboxImage:
    """An inert candidate. The caller owns the session lease and idle turn boundary."""

    store: SandboxStore | None
    bindings: PtcBindings | None
    _agent: str
    _provider: str | None
    _functions: str | None = field(repr=False)

    def check_policy(self, agent: McpAgent) -> None:
        """Check the target before publication, not just after displacing live state."""
        if agent.name != self._agent:
            raise ValueError("sandbox belongs to a different agent")
        runtime = agent._ptc.runtime()
        # An empty branch can still inherit an allocator floor from another tip.
        if runtime is None and self.store is not None and self.store.keys():
            raise SandboxPolicyError(
                "PTC disabled in the current runtime; this session contains saved PTC values. "
                + (
                    "Resume with --ptc on local Windows."
                    if os.name == "nt"
                    else "Resume in a local POSIX environment with PTC enabled."
                )
            )
        if runtime is not None and self.bindings is not None:
            runtime.check_literal_reservations(self.bindings.functions)
            runtime.check_literal_reservations(self.bindings.helper_names)
        if self._functions is not None and (
            runtime is None or not runtime.session_helpers or runtime._provider != self._provider
        ):
            raise SandboxPolicyError(
                "session helpers unavailable under current PTC policy or provider"
            )

    async def install(self, agent: McpAgent) -> frozenset[str]:
        self.check_policy(agent)
        runtime = agent._ptc.current_runtime
        target = runtime.store if runtime is not None else None
        high_water = target._last_output_index if target is not None else 0
        agent._ptc.reset_conversation()
        if target is not None:
            if self.store is not None:
                target.copy_values_from(self.store)
            target._last_output_index = max(high_water, target._last_output_index)
            if self._functions is not None:
                # Never activate definitions read back from a mutable data store.
                target.restore_verified_functions(self._functions)
        return await agent._ptc.restore_bindings(
            self.bindings or PtcBindings({}, {}), reconcile_tools=agent._list_cached_tools
        )


def _payload(kind: str, data: bytes) -> object:
    doc = json.loads(data)
    if not isinstance(doc, dict) or kind not in doc or _object(kind, ptc._dumps(doc[kind])) != data:
        raise ValueError(f"invalid sandbox {kind} object")
    return doc[kind]


def _ordered_sets(value: object) -> object:
    """Compare tagged sets independent of process hash order, without rewriting the store."""
    if isinstance(value, list):
        return [_ordered_sets(item) for item in value]
    if isinstance(value, dict):
        result = {key: _ordered_sets(item) for key, item in value.items()}
        for key in ("$set", "$frozenset"):
            if isinstance(items := result.get(key), list):
                items.sort(key=ptc._dumps)
        return result
    return value


def validated_value(data: bytes) -> object:
    value = _payload("value", data)
    # restore_values packs already-tagged JSON and normally decodes only on load.
    # Reject malformed tags now, not on the first cell after a switch.
    try:
        encoded = ptc._encode(ptc._decode(value))
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("invalid tagged sandbox value") from exc
    if value != encoded and _ordered_sets(value) != _ordered_sets(encoded):
        raise ValueError("invalid tagged sandbox value")
    return value


def _verify(scope: SandboxScope, data: bytes) -> str:
    doc = json.loads(data)
    if (
        not isinstance(doc, dict)
        or list(doc) != ["version", "functions", "functions_mac"]
        or not data.startswith(b'{"version":1,')
        or ptc._dumps(doc).encode() != data
    ):
        raise ValueError("invalid helper registry")
    try:
        return scope.helpers().verify(doc)
    except (OSError, ValueError, RuntimeError) as exc:
        raise ValueError("unverified session helpers") from exc


def decode_sandbox(
    root: Root,
    scope: SandboxScope,
    read: Callable[[Ref], bytes],
    *,
    output_index: int,
) -> SandboxImage:
    """Validate verified journal objects off-agent, retaining the session allocator floor."""
    if root.registry == "unavailable":
        raise ValueError("session helpers unavailable")
    ledger = PtcNameLedger()
    bindings = None
    if root.bindings is not None:
        data = read(root.bindings)
        intent = _Bindings.model_validate_json(data)
        if intent.model_dump_json().encode() != data:
            raise ValueError("invalid sandbox bindings")
        bindings = intent.bindings
        ledger.restore(bindings)

    # Check logical bytes before reading; many keys can share one large object.
    overhead = len(_object("value", ""))
    if sum(len(v.key.encode()) + v.data.size - overhead for v in root.values) > ptc.MAX_STORE_BYTES:
        raise ValueError("sandbox exceeds store quota")
    index = _payload("helper_index", read(root.helper_index)) if root.helper_index else {}
    values = {}
    automatic = []
    for entry in root.values:
        ptc._check_key(entry.key)
        number = ptc._auto_retained_index(entry.key)
        if (number and number > root.output_index) or (
            entry.automatic and (not number or entry.key != f"{ptc.AUTO_RETAINED_PREFIX}{number}")
        ):
            raise ValueError("invalid sandbox output handle")
        if entry.automatic:
            automatic.append(entry.key)
        values[entry.key] = validated_value(read(entry.data))

    store = SandboxStore()
    high_water = max(output_index, root.output_index)
    store.restore_values(
        {
            "version": 1,
            "values": values,
            "auto_keys": automatic,
            "last_output_index": high_water,
            "helper_index": index,
        }
    )
    if store._last_output_index != high_water or store.helpers.checkpoint() != index:
        raise ValueError("invalid sandbox state")

    functions = provider = None
    if root.registry is not None:
        functions = _verify(scope, read(root.registry))
        checkpoint = HelperCheckpoint.model_validate_json(functions)
        checkpoint.rebuild(store.helpers, ledger)
        # Include reservations supplied only by the verified helper registry in
        # the pre-install policy check, before any live state is displaced.
        bindings = ledger.snapshot()
        provider = checkpoint.provider
        store.restore_verified_functions(functions)
    if bindings and ledger.helper_names.intersection(bindings.functions):
        raise ValueError("conflicting sandbox reservations")
    return SandboxImage(
        store if store.has_state else None, bindings, scope.agent, provider, functions
    )
