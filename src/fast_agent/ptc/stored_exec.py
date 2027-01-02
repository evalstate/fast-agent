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
MAX_DEFINITION_BYTES = 8 * 1024


@dataclass(frozen=True, slots=True)
class HelperDeclaration:
    name: str
    signature: str
    source: str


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


def _signature(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Show the calling convention, never literal defaults or string annotations."""
    args = fn.args
    positional = [*args.posonlyargs, *args.args]
    parts: list[str] = []

    def parameter(arg: ast.arg, optional: bool = False) -> str:
        annotation = f": {arg.annotation.id}" if isinstance(arg.annotation, ast.Name) else ""
        return arg.arg + annotation + ("=…" if optional else "")

    for i, arg in enumerate(positional, 1):
        parts.append(parameter(arg, i > len(positional) - len(args.defaults)))
        if i == len(args.posonlyargs):
            parts.append("/")
    if args.vararg:
        parts.append("*" + parameter(args.vararg))
    elif args.kwonlyargs:
        parts.append("*")
    for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        parts.append(parameter(arg, default is not None))
    if args.kwarg:
        parts.append("**" + parameter(args.kwarg))
    prefix = "async " if isinstance(fn, ast.AsyncFunctionDef) else ""
    return f"{prefix}{fn.name}({', '.join(parts)})"


def describe_helper(source: str) -> HelperDeclaration | None:
    parsed = _describe_helper(source)
    return parsed[0] if parsed else None


def _describe_helper(
    source: str,
) -> tuple[HelperDeclaration, ast.FunctionDef | ast.AsyncFunctionDef] | None:
    """One inert declaration. Feeding it separately must not run user expressions."""
    try:
        if len(source) > MAX_DEFINITION_BYTES or len(source.encode()) > MAX_DEFINITION_BYTES:
            return None
        body = _parse(source).body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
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
    return HelperDeclaration(fn.name, _signature(fn), source), fn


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
    code: str, store: SandboxStore, *, literal_blocks: bool = False
) -> tuple[tuple[str, HelperDeclaration] | None, StoredExec | None]:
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
        saved = _literal_store(code, tree.body[0])
        index = 1 if saved else 0
        stmt = tree.body[index] if len(tree.body) > index else None
        key = _exec_key(code, stmt) if stmt else None
        if saved:
            source = saved[1]
        elif key:
            source = store.literal_source(key)
        else:
            return None, None
        if source is None or not (parsed := _describe_helper(source)):
            return None, None
        declaration, fn = parsed
        literal = (saved[0], declaration) if saved else None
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
    if literal_blocks:
        # Only a recognized reload is restricted; storing text remains inert.
        from fast_agent.ptc.helper_syntax import check_stored_literals

        check_stored_literals(fn)
    lines[stmt.lineno - 1] = prefix + args
    return literal, StoredExec(key, declaration.name, source, b"\n".join(lines).decode())
