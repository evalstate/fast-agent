"""Behavior of the host-side (non-executing) @persist syntax pass."""

from __future__ import annotations

import warnings

import pytest

from fast_agent.ptc.helper_syntax import parse_cell


def test_extract_leading_block_verbatim_and_keep_caller_positions() -> None:
    label = (
        'def label(n: int, *, prefix="λ") -> str:\r\n'
        "    # preserve the body\r\n"
        '    return f"{prefix}: {n}"  # café'
    )
    run = "async def run(n, /, *args, **kw):\r\n    return await report(text=label(n))"
    caller = 'print("λ\\n@persist"); await run(3)'
    code = (
        f"# first\r\n@persist # marker\r\n{label}\r\n\r\n# second\r\n@ persist\r\n{run}\r\n{caller}"
    )
    cell = parse_cell(code)
    first, second = cell.declarations
    assert (first.name, first.line, first.source) == ("label", 3, label)
    assert first.signature == "label(n: int, *, prefix=…)"
    assert not first.references
    assert (second.name, second.line, second.source) == ("run", 9, run)
    assert second.signature == "async run(n, /, *args, **kw)"
    assert second.references == {"label", "report"}
    assert cell.caller == "# first" + "\r\n" * 6 + "# second" + "\r\n" * 4 + caller
    assert cell.references == {"print", "run"}
    assert not cell.bindings and not cell.dynamic


def test_definition_only_cell_does_not_execute_or_warn() -> None:
    with warnings.catch_warnings(record=True, action="always", category=SyntaxWarning) as emitted:
        cell = parse_cell(r"""@persist
def crash(x=None) -> None:
    pattern = "\d+"
    raise RuntimeError(pattern)""")
    assert cell.caller.strip() == ""
    assert not emitted
    assert cell.declarations[0].references == {"RuntimeError"}


@pytest.mark.parametrize(
    "source",
    [
        "@persist()\ndef f(): pass",
        "@(persist)\ndef f(): pass",
        "persist = lambda f: f\n@persist\ndef f(): pass",
        "@ns.persist\ndef f(): pass",
        "alias = persist\n@alias\ndef f(): pass",
        "@persist\n@other\ndef f(): pass",
        "@other\n@persist\ndef f(): pass",
        "print(1)\n@persist\ndef f(): pass",
        "if ready:\n    @persist\n    def f(): pass",
        "def outer():\n    @persist\n    def f(): pass",
        "@persist\nclass C: pass",
        "@persist\ndef a():\n    @persist\n    def b(): pass",
        "@persist\ndef a(): pass\nlocal = 42\n@persist\ndef b(): pass",
    ],
)
def test_only_bare_leading_markers(source: str) -> None:
    with pytest.raises(ValueError, match="@persist"):
        parse_cell(source)


@pytest.mark.parametrize(
    ("header", "reason"),
    [
        ("def f(x=dispatch()): pass", "literal"),
        ("def f(x=cfg.value): pass", "literal"),
        ("def f(x=1 + 2): pass", "literal"),
        ("def f(x=...): pass", "literal"),
        ("def f(*, x=[]): pass", "literal"),
        ("def f(x: dispatch()): pass", "annotation"),
        ("def f(x: list[str]): pass", "annotation"),
        ('def f(*x: "str"): pass', "annotation"),
        ("def f(**x: pkg.Type): pass", "annotation"),
        ("def f(x: MyType): pass", "annotation"),
        ("def f() -> dispatch(): pass", "annotation"),
        ("def f[T](x): pass", "type parameters"),
        ("def f(x: dispatch(), x): pass", "duplicate|annotation"),
        ("def _f(): pass", "public"),
        ("def café(): pass", "ASCII"),
        ("def K(): pass", "ASCII"),  # AST normalizes the Kelvin sign to K
        (f"def {'f' * 65}(): pass", "64"),
    ],
)
def test_headers_are_public_and_inert(header: str, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        parse_cell("@persist\n" + header)


def test_duplicate_sync_and_async_name() -> None:
    with pytest.raises(ValueError, match="Duplicate.*run"):
        parse_cell("@persist\ndef run(): pass\n@persist\nasync def run(): pass")


def test_free_names_include_nested_dependencies_not_local_shadows() -> None:
    cell = parse_cell("""@persist
async def batch(rows, /, *args, tool=None, **kw):
    import math as m
    from collections import Counter
    def inner(x=seed):
        return m.floor(x) + Counter(rows)[tool] + offset
    results = [await run(row) for row in rows if keep(row)]
    return results, (lambda run: run(inner(), *args, **kw))
offset = 3
answer = await batch(inputs)
answer""")
    # The runtime must validate offset against its catalog, not the caller's locals.
    assert cell.declarations[0].references == {"seed", "offset", "run", "keep"}
    assert cell.references == {"batch", "inputs"}
    assert cell.bindings == {"offset", "answer"}


def test_comprehensions_keep_first_iterable_and_walrus_in_the_right_scope() -> None:
    cell = parse_cell("""pairs = {(last := item): helper(item) for group in group()
         for item in group if check(item)}
[(lambda helper: helper(value))(item) for item in pairs]
{run for run in values}
sum(x for x in values)
last""")
    assert cell.references == {"group", "helper", "check", "value", "values", "sum"}
    assert cell.bindings == {"pairs", "last"}


def test_nested_classes_do_not_capture_method_globals() -> None:
    cell = parse_cell("""@persist
def run():
    class C:
        tool = 42
        def method(self): return tool
    return C()""")
    assert cell.declarations[0].references == {"tool"}


def test_module_writes_and_deletes_include_implicit_binding_sites() -> None:
    cell = parse_cell("""import pkg.mod
from elsewhere import f as g
for left, *rest in items:
    with context() as stream:
        try:
            del old
        except Error as err:
            data.key = err
def local(a):
    global exported
    exported = a
    inner = 1
match value:
    case {"x": [head, *tail], **extra}: pass
""")
    assert cell.bindings == {
        "pkg",
        "g",
        "left",
        "rest",
        "stream",
        "old",
        "err",
        "local",
        "exported",
        "head",
        "tail",
        "extra",
    }
    assert cell.references == {"items", "context", "Error", "data", "value"}


def test_plain_cell_keeps_local_defs_and_counts_function_values_not_strings() -> None:
    code = """# @persist
def local(run): return run
note = "@persist"
local("run"), map(helper, rows), obj.method()"""
    cell = parse_cell(code)
    assert cell.caller == code
    assert not cell.declarations
    assert cell.references == {"map", "helper", "rows", "obj"}
    assert cell.bindings == {"local", "note"}


@pytest.mark.parametrize(
    "statement",
    [
        "exec(source)",
        "alias = eval",
        "table = globals()",
        "locals()",
        "vars()",
        "import builtins as ns",
        "from builtins import exec as do",
        "from math import *",
    ],
)
def test_namespace_access_is_flagged_for_callers_and_rejected_in_helpers(statement: str) -> None:
    assert parse_cell(statement).dynamic
    with pytest.raises(ValueError, match="dynamic"):
        parse_cell(f"@persist\ndef f(): {statement}")


@pytest.mark.parametrize("statement", ["global x", "nonlocal x"])
def test_nested_scope_escapes_rejected(statement: str) -> None:
    with pytest.raises(ValueError, match=statement.split()[0]):
        parse_cell(f"@persist\ndef f():\n    def inner(): {statement}")


def test_utf8_and_count_limits_fail_closed() -> None:
    with pytest.raises(ValueError, match="8 KiB"):
        parse_cell('@persist\ndef f(): return "' + "λ" * 4096 + '"')
    with pytest.raises(ValueError, match="64 KiB"):
        parse_cell("#" + "λ" * 32768)
    with pytest.raises(ValueError, match="32"):
        parse_cell("".join(f"@persist\ndef f{i}(): pass\n" for i in range(33)))


def test_malformed_cells_are_not_partially_extracted() -> None:
    with pytest.raises(ValueError, match="line 3"):
        parse_cell("@persist\ndef f(): pass\nawait f(")
    with pytest.raises(ValueError, match="CRLF"):
        parse_cell("@persist\rdef run(): pass")


@pytest.mark.parametrize("control", ["\x1b", "\x9b", "\u202e"])
def test_control_characters_must_be_escaped_in_saved_source(control: str) -> None:
    with pytest.raises(ValueError, match="control"):
        parse_cell(f"@persist\ndef f(): return 'x' # {control}")
    text = f"print('{control}')"
    assert parse_cell(text).caller == text


def test_surrogates_and_pathological_nesting_are_diagnosed() -> None:
    with pytest.raises(ValueError, match="UTF-8"):
        parse_cell("\ud800")
    with pytest.raises(ValueError, match="complex"):
        parse_cell("x" + "+x" * 3000)


def test_dynamic_access_before_rebinding_but_not_a_shadowed_local() -> None:
    assert parse_cell("exec(source)\nexec = f").dynamic
    assert not parse_cell("def f(exec): return exec(42)").dynamic
    assert not parse_cell("[eval(x) for eval in callbacks]").dynamic


def test_recursion_and_forward_references_reach_the_cycle_checker() -> None:
    first, second = parse_cell(
        "@persist\ndef a(): return b()\n@persist\ndef b(): return b()"
    ).declarations
    assert first.references == second.references == {"b"}
