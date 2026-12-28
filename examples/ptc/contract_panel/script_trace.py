"""Compare a deliberately small sandbox language by data flow, never by execution."""

from __future__ import annotations

import ast
from typing import Any

INSTRUCTIONS = """Propose a single sandbox cell; do not run it. Reply with one JSON object whose only field is "script", a string of Python source (escape newlines as \\n). No fences.
Use straight-line expressions and optional simple local assignments. Only call the required sandbox helpers, awaiting async calls directly. Use only string, integer or boolean literals, variables, and string-key subscripts. No imports, operators, branches, loops, unpacking or other calls. Use only the arguments needed for the requested behavior; omit default-valued options unless asked for explicitly. Use the final expression for a returned value; print only if asked."""

ASYNC = {
    "store",
    "load",
    "process",
    "shell",
    "attach_media",
    "edit_file",
    "write_text_file",
    "search_tools",
}
SYNC = {"show", "print", "slice_file"}
POSITIONAL = {
    "store": ("key", "value"),
    "load": ("key", "default"),
    "slice_file": ("path", "start", "end"),
    "show": ("r", "n", "pattern"),
    "print": ("#value",),
}


def trace(source: str) -> tuple[list[Any], Any, set[str]]:
    """Symbolically number calls, retaining argument provenance and the final value."""
    if len(source) > 4096:
        raise ValueError("source too long")
    tree = ast.parse(source, feature_version=(3, 14))
    if not tree.body or sum(1 for _ in ast.walk(tree)) > 256:
        raise ValueError("expected a short cell")

    variables: dict[str, Any] = {}
    inputs: set[str] = set()
    calls: list[Any] = []

    def expression(node: ast.expr) -> Any:
        if isinstance(node, ast.Constant) and type(node.value) in (str, int, bool):
            return (type(node.value).__name__, node.value)
        if isinstance(node, ast.Name):
            if node.id in variables:
                return variables[node.id]
            if node.id in {"detail", "job"}:
                inputs.add(node.id)
                return ("input", node.id)
            raise ValueError("unknown variable")
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            # Keep even an unused indexing operation: it may raise.
            calls.append(("index", expression(node.value), node.slice.value))
            return ("result", len(calls))
        awaited = isinstance(node, ast.Await)
        call = node.value if isinstance(node, ast.Await) else node
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
            raise ValueError("unsupported expression")
        name = call.func.id
        if name not in (ASYNC if awaited else SYNC):
            raise ValueError("unknown helper or incorrect await")
        params = POSITIONAL.get(name, ())
        if len(call.args) > len(params):
            raise ValueError("unexpected positional argument")
        kwargs = {params[i]: expression(arg) for i, arg in enumerate(call.args)}
        for kw in call.keywords:
            if kw.arg is None or kw.arg in kwargs:
                raise ValueError("unpacking or duplicate argument")
            kwargs[kw.arg] = expression(kw.value)
        calls.append(("call", name, kwargs))
        return None if name in {"store", "print"} else ("result", len(calls))

    result = None
    for stmt in tree.body:
        if isinstance(stmt, ast.Expr):
            result = expression(stmt.value)
        elif (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            name = stmt.targets[0].id
            if name in ASYNC | SYNC or name == "__debug__":
                raise ValueError("reserved assignment")
            variables[name] = expression(stmt.value)
            result = None
        else:
            raise ValueError("unsupported statement")
    return calls, result, inputs
