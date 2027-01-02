"""Split leading PTC helper declarations from a cell without running any Python."""

from __future__ import annotations

import ast
import io
import re
import tokenize
from dataclasses import dataclass

from fast_agent.ptc.literals import LITERAL_NAMES
from fast_agent.ptc.stored_exec import MAX_DEFINITION_BYTES, HelperDeclaration, _parse, _signature

_MAX_CELL_BYTES = 64 * 1024
_MAX_DECLARATIONS = 32
_MAX_NAME = 64
_TYPES = frozenset("bool bytes dict float frozenset int list object set str tuple".split())
_CONTROLS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")
_DYNAMIC = {"exec", "eval", "globals", "locals", "vars", "__builtins__", "__import__"}
_MARKER_ERROR = (
    "Use @persist alone on a leading top-level def or async def, before any other code. "
    "No calls, aliases or stacked decorators."
)

type _Function = ast.FunctionDef | ast.AsyncFunctionDef


@dataclass(frozen=True, slots=True)
class EntryPoint:
    """Where a checked, sandbox-local increment can go without changing the saved source."""

    line: int
    column: int  # AST offsets are UTF-8 bytes.
    before: str
    after: str

    @property
    def adds_line(self) -> bool:
        return self.after == "\n"

    def probe(self, counter: str, index: int) -> str:
        return f"{self.before}{counter}[{index}] += 1{self.after}"


def _entry_point(fn: _Function, source: str) -> EntryPoint:
    first = fn.body[0]
    if ast.get_docstring(fn, clean=False) is not None:
        # Leave the docstring first, even in a single-line suite.
        assert first.end_lineno is not None and first.end_col_offset is not None
        return EntryPoint(first.end_lineno, first.end_col_offset, "; ", "")
    # The first INDENT also precedes a nested def's decorators, unlike its AST position.
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.INDENT:
            return EntryPoint(token.start[0], 0, token.string, "\n")
    return EntryPoint(first.lineno, first.col_offset, "", "; ")


@dataclass(frozen=True, slots=True)
class Declaration(HelperDeclaration):
    line: int
    references: frozenset[str]
    entry: EntryPoint

    def instrumented(self, counter: str, index: int) -> str:
        point = self.entry
        lines = self.source.split("\n")
        line = lines[point.line - 1].encode()
        probe = point.probe(counter, index).encode()
        lines[point.line - 1] = (line[: point.column] + probe + line[point.column :]).decode()
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class ParsedCell:
    caller: str
    declarations: tuple[Declaration, ...]
    references: frozenset[str]
    bindings: frozenset[str]
    dynamic: bool


def literal_conflict(name: str, references: frozenset[str]) -> str | None:
    """A helper may receive text as an argument, but cannot keep a call-local binding."""
    if name in LITERAL_NAMES:
        return f"`{name}` is reserved. Choose a different helper name."
    if captured := references & LITERAL_NAMES:
        return f"`{min(captured)}` is call-local. Pass the text to `{name}` as an argument instead."
    return None


class _Scope(ast.NodeVisitor):
    """Collect reads and bindings separately: a binding shadows throughout its scope.

    The caller can contain top-level await, which symtable.symtable cannot parse.
    Keep comprehension targets local even on hosts that inline comprehensions.
    """

    def __init__(self, parent: _Scope | None = None, *, check_markers: bool = True) -> None:
        self.root = parent.root if parent else self
        self.check_markers = check_markers
        self.enclosing = self
        self.walrus = self
        self.reads: set[str] = set()
        self.bindings: set[str] = set()
        self.globals: set[str] = set()
        self.dynamic = False

    def block(self, body: list[ast.stmt]) -> None:
        for statement in body:
            self.visit(statement)

    def absorb(self, child: _Scope) -> None:
        # Explicit global accesses bypass intervening scopes.
        self.root.bindings.update(child.globals & child.bindings)
        self.root.reads.update(child.globals & child.reads)
        self.enclosing.reads.update(child.reads - child.bindings - child.globals)

    def references(self) -> frozenset[str]:
        free = frozenset(self.reads - self.bindings)
        if self.check_markers and "persist" in free:
            raise ValueError(_MARKER_ERROR)
        return free

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            self.reads.add(node.id)
        else:
            self.bindings.add(node.id)

    def visit_Global(self, node: ast.Global) -> None:
        self.globals.update(node.names)

    def visit_Import(self, node: ast.Import | ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.name == "*":
                self.root.dynamic = True
                continue
            if isinstance(node, ast.ImportFrom):
                self.root.dynamic |= node.module == "builtins" and alias.name in _DYNAMIC
            elif alias.name == "builtins":
                self.root.dynamic = True
            self.bindings.add(alias.asname or alias.name.partition(".")[0])

    visit_ImportFrom = visit_Import

    def visit_ExceptHandler(self, node: ast.ExceptHandler | ast.MatchAs | ast.MatchStar) -> None:
        if node.name:
            self.bindings.add(node.name)
        self.generic_visit(node)

    visit_MatchAs = visit_MatchStar = visit_ExceptHandler

    def visit_MatchMapping(self, node: ast.MatchMapping) -> None:
        if node.rest:
            self.bindings.add(node.rest)
        self.generic_visit(node)

    def decorators(self, node: _Function | ast.ClassDef) -> None:
        self.bindings.add(node.name)
        for decorator in node.decorator_list:
            if self.root.check_markers:
                for part in ast.walk(decorator):
                    match part:
                        case ast.Name("persist") | ast.Attribute(_, "persist"):
                            raise ValueError(_MARKER_ERROR)
            self.visit(decorator)

    def visit_FunctionDef(self, node: _Function | ast.Lambda) -> None:
        if not isinstance(node, ast.Lambda):
            self.decorators(node)
            if node.returns:
                self.visit(node.returns)
        # Defaults and annotations are evaluated in the enclosing scope.
        self.visit(node.args)
        child = _Scope(self)
        child.bindings.update(_parameters(node.args))
        if isinstance(node, ast.Lambda):
            child.visit(node.body)
        else:
            child.block(node.body)
        self.absorb(child)

    visit_AsyncFunctionDef = visit_Lambda = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.decorators(node)
        for expr in [*node.bases, *node.keywords]:
            self.visit(expr)
        child = _Scope(self)
        child.enclosing = self.enclosing  # Methods do not close over class attributes.
        child.block(node.body)
        self.absorb(child)

    def visit_ListComp(
        self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp
    ) -> None:
        # Only the first iterable is evaluated outside the comprehension.
        self.visit(node.generators[0].iter)
        child = _Scope(self)
        child.walrus = self.walrus
        for index, generator in enumerate(node.generators):
            if index:
                child.visit(generator.iter)
            child.visit(generator.target)
            for condition in generator.ifs:
                child.visit(condition)
        if isinstance(node, ast.DictComp):
            child.visit(node.key)
            child.visit(node.value)
        else:
            child.visit(node.elt)
        self.absorb(child)

    visit_SetComp = visit_DictComp = visit_GeneratorExp = visit_ListComp

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.walrus.visit(node.target)
        self.visit(node.value)


def check_stored_literals(fn: _Function) -> None:
    # Stored reloads also work without session persistence, where `persist`
    # may be an ordinary tool. Inspect only free reads and global writes.
    scope = _Scope(check_markers=False)
    try:
        scope.visit(fn)
    except (RecursionError, MemoryError, OverflowError):
        raise ValueError("Stored definition is too complex to inspect.") from None
    if problem := literal_conflict(fn.name, scope.references() | scope.bindings):
        raise ValueError(problem)


def _parameters(args: ast.arguments) -> dict[str, ast.arg]:
    params = [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]
    by_name: dict[str, ast.arg] = {}
    for param in params:
        if param is not None:
            if param.arg in by_name:
                raise ValueError(f"Remove duplicate argument {param.arg}.")
            by_name[param.arg] = param
    return by_name


def _validate_header(fn: _Function, source: str) -> set[str]:
    # AST identifiers are NFKC-normalized. Check the submitted spelling too.
    tokens = tokenize.generate_tokens(io.StringIO(source).readline)
    if isinstance(fn, ast.AsyncFunctionDef):
        next(tokens)
    next(tokens)  # def
    name = next(tokens).string
    if not name.isascii() or name != fn.name or name.startswith("_") or len(name) > _MAX_NAME:
        raise ValueError(f"Use a public ASCII helper name of at most {_MAX_NAME} characters.")
    if fn.type_params:
        raise ValueError(f"Remove type parameters from @persist helper {name}.")
    args = fn.args
    for default in [*args.defaults, *args.kw_defaults]:
        if default is None or isinstance(default, ast.Constant) and default.value is not Ellipsis:
            continue
        if (
            isinstance(default, ast.UnaryOp)
            and isinstance(default.op, (ast.USub, ast.UAdd))
            and isinstance(default.operand, ast.Constant)
            and type(default.operand.value) in (int, float)
        ):
            continue
        raise ValueError(f"{name}: use only immutable scalar literal defaults with @persist.")
    params = _parameters(args)
    for annotation in [fn.returns, *(p.annotation for p in params.values())]:
        if annotation is None or isinstance(annotation, ast.Constant) and annotation.value is None:
            continue
        if not isinstance(annotation, ast.Name) or annotation.id not in _TYPES:
            raise ValueError(
                f"{name}: omit annotations or use bare types (list, dict, str, int, None) with @persist."
            )
    return set(params)


def _declaration(source: str, line: int) -> Declaration:
    if len(source.encode()) > MAX_DEFINITION_BYTES:
        raise ValueError("Each @persist definition must be at most 8 KiB. See await helpers().")
    if _CONTROLS.search(source):
        raise ValueError("Escape control characters in @persist source.")
    # Validate the actual text to be fed separately, not only the AST of the cell.
    body = _parse(source).body
    if len(body) != 1 or not isinstance(fn := body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        raise ValueError(_MARKER_ERROR)
    if fn.decorator_list or fn.name == "persist":
        raise ValueError(_MARKER_ERROR)
    params = _validate_header(fn, source)
    if any(isinstance(n, (ast.Global, ast.Nonlocal)) for n in ast.walk(fn)):
        raise ValueError(f"{fn.name}: pass arguments instead of using global or nonlocal.")
    scope = _Scope()
    scope.bindings.update(params)
    scope.block(fn.body)
    references = scope.references()
    if scope.dynamic or not _DYNAMIC.isdisjoint(references):
        raise ValueError(
            f"{fn.name}: use explicit names, not exec, eval or dynamic namespace access."
        )
    return Declaration(fn.name, _signature(fn), source, line, references, _entry_point(fn, source))


def _split(code: str) -> ParsedCell:
    if len(code) > _MAX_CELL_BYTES or len(code.encode()) > _MAX_CELL_BYTES:
        raise ValueError("Cells with session helpers must be at most 64 KiB. Split this cell.")
    if "\r" in code.replace("\r\n", ""):
        raise ValueError("Use LF or CRLF line endings with session helpers.")
    tree = _parse(code)
    lines = code.split("\n")
    declarations: list[Declaration] = []
    names: set[str] = set()
    for stmt in tree.body:
        if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            break
        match stmt.decorator_list:
            case [ast.Name("persist", lineno=line)]:
                text = lines[line - 1].partition("#")[0].strip()
            case _:
                break
        if not text.startswith("@") or text[1:].strip() != "persist":
            raise ValueError(_MARKER_ERROR)
        if len(names) >= _MAX_DECLARATIONS:
            raise ValueError("At most 32 @persist definitions per cell. See await helpers().")
        assert stmt.end_lineno is not None
        start, end = stmt.lineno - 1, stmt.end_lineno
        source = "\n".join(lines[start:end]).removesuffix("\r")
        declaration = _declaration(source, stmt.lineno)
        if declaration.name in names:
            raise ValueError(f"Duplicate @persist definition: {declaration.name}. Define it once.")
        names.add(declaration.name)
        declarations.append(declaration)
        for i in range(line - 1, end):
            lines[i] = "\r" if lines[i].endswith("\r") else ""

    scope = _Scope()
    scope.block(tree.body[len(declarations) :])
    return ParsedCell(
        caller="\n".join(lines),
        declarations=tuple(declarations),
        references=scope.references(),
        bindings=frozenset(scope.bindings),
        # A module-level read can precede a later rebinding of exec, etc.
        dynamic=scope.dynamic or not _DYNAMIC.isdisjoint(scope.reads),
    )


def parse_cell(code: str) -> ParsedCell:
    """Parse syntax only. The runtime resolves free names against the live catalog."""
    try:
        return _split(code)
    except UnicodeEncodeError:
        raise ValueError("Use valid UTF-8 text with session helpers.") from None
    except SyntaxError as exc:
        raise ValueError(f"Invalid Python on line {exc.lineno}: {exc.msg}") from None
    except (RecursionError, MemoryError, OverflowError):
        raise ValueError("Cell is too complex to parse for session helpers. Split it.") from None
