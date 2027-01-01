"""Recognize a narrow, explicit ``exec(await load("key"))`` idiom, never evaluate it here."""

from __future__ import annotations

import ast
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fast_agent.ptc.store import SandboxStore

# Bound parsing on the host independently of the (much larger) data store.
_MAX_CELL_BYTES = 64 * 1024
_MAX_DEFINITION_BYTES = 8 * 1024


@dataclass(frozen=True, slots=True)
class StoredExec:
    key: str
    name: str
    source: str
    caller: str


def _parse(source: str) -> ast.Module:
    # Parsing sandbox text (e.g. regex escapes) must not warn on the host terminal.
    with warnings.catch_warnings(action="ignore", category=SyntaxWarning):
        return ast.parse(source)


def _declaration(source: str) -> str | None:
    """One inert declaration. Feeding it separately must not run user expressions."""
    if len(source.encode()) > _MAX_DEFINITION_BYTES:
        return None
    body = _parse(source).body
    if len(body) != 1 or not isinstance(fn := body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    if fn.decorator_list or fn.type_params:
        return None
    args = fn.args
    defaults = [*args.defaults, *args.kw_defaults]
    if any(d is not None and not isinstance(d, ast.Constant) for d in defaults):
        return None
    params = [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]
    annotations = [fn.returns, *(p.annotation for p in params if p is not None)]
    if any(a is not None and not isinstance(a, (ast.Name, ast.Constant)) for a in annotations):
        return None
    if any(isinstance(n, ast.Name) and n.id in {"exec", "eval"} for n in ast.walk(fn)):
        return None
    return fn.name


def _string_literal(code: str, node: ast.expr) -> str | None:
    if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
        return None
    if "\r\n" not in code or node.lineno == node.end_lineno:
        return node.value
    # CPython normalizes physical CRLF in triple quotes, Monty keeps it. Recover
    # only a verbatim literal; don't guess how escapes or concatenation map.
    segment = ast.get_source_segment(code, node)
    if segment is None or "\r\n" not in segment:
        return node.value
    quoted = segment.lstrip("rRuU")
    if quoted[:3] not in ('"""', "'''"):
        return None
    original = quoted[3:-3]
    return original if original.replace("\r\n", "\n") == node.value else None


def _literal_store(code: str, stmt: ast.stmt) -> tuple[str, str] | None:
    match stmt:
        case ast.Expr(ast.Await(ast.Call(ast.Name("store"), [k, v], []))):
            key = _string_literal(code, k)
            source = _string_literal(code, v)
            if key and source:
                return key, source
    return None


def _exec_key(code: str, stmt: ast.stmt) -> str | None:
    match stmt:
        case ast.Expr(ast.Call(ast.Name("exec"), [ast.Await(load)], [])):
            match load:
                case ast.Call(ast.Name("load"), [key], []):
                    return _string_literal(code, key)
    return None


def inspect_stored_exec(
    code: str, store: SandboxStore
) -> tuple[tuple[str, str] | None, StoredExec | None]:
    """A leading literal store and/or a leading explicit reload, with no intervening code.

    Return the literal for provenance even if this cell just stores the definition.
    A candidate is only used after Monty rejects the original cell before execution.
    """
    if len(code) > _MAX_CELL_BYTES:
        return None, None
    if not (("store" in code and "def" in code) or ("exec" in code and "load" in code)):
        return None, None
    try:
        if len(code.encode()) > _MAX_CELL_BYTES or "\r" in code.replace("\r\n", ""):
            return None, None
        tree = _parse(code)
        if not tree.body:
            return None, None
        literal = _literal_store(code, tree.body[0])
        index = 1 if literal else 0
        stmt = tree.body[index] if len(tree.body) > index else None
        key = _exec_key(code, stmt) if stmt else None
        if literal:
            source = literal[1]
        elif key:
            source = store.literal_source(key)
        else:
            return None, None
        if source is None or not (name := _declaration(source)):
            return None, None
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        # Host and Monty syntax can differ. Leave the original program and diagnostics alone.
        return None, None

    if not key or not stmt or (literal and key != literal[0]):
        return literal, None
    if sum(isinstance(n, ast.Name) and n.id in {"exec", "eval"} for n in ast.walk(tree)) != 1:
        return literal, None

    # Remove only the leading `exec` token. Keep the real load and caller line numbers.
    # AST columns are UTF-8 byte offsets, even after a non-ASCII literal on the same line.
    lines = code.encode().split(b"\n")
    line = lines[stmt.lineno - 1]
    prefix, call = line[: stmt.col_offset], line[stmt.col_offset :]
    args = call[4:].lstrip(b" \t")
    if not call.startswith(b"exec") or not args.startswith(b"("):
        return literal, None
    lines[stmt.lineno - 1] = prefix + args
    return literal, StoredExec(key, name, source, b"\n".join(lines).decode())
