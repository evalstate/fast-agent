import ast
import io
import re
import tokenize
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from pygments.lexer import Lexer, bygroups, inherit, using
from pygments.lexers.python import PythonLexer
from pygments.lexers.shell import PowerShellLexer
from pygments.token import String

from fast_agent.tools.shell_command import shell_heredoc_bodies, shell_inline_code_spans

_LANGUAGE_BY_EXTENSION: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
    ".jsx": "jsx",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".md": "markdown",
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "bash",
    ".xml": "xml",
    ".html": "html",
    ".css": "css",
    ".sql": "sql",
}

_LANGUAGE_BY_NAME: dict[str, str] = {
    "dockerfile": "dockerfile",
}

_INTERPRETER_LANGUAGE: dict[str, str] = {
    "lua": "lua",
    "node": "javascript",
    "nodejs": "javascript",
    "osascript": "applescript",
    "perl": "perl",
    "php": "php",
    "ruby": "ruby",
    "tsx": "typescript",
}


_PYTHON_STDIN = (
    r"(?:python(?:\d+(?:\.\d+)*)?(?:\.exe)?|py(?:\.exe)?(?:[ \t]+-\d+(?:\.\d+)*)?)[ \t]+-"
)
_POWERSHELL_STDIN = (
    r"(?:pwsh|powershell)(?:\.exe)?(?:[ \t]+-(?:NoLogo|NoProfile|NonInteractive|Sta|Mta))*"
    r"[ \t]+-(?:Command|File|c|f)[ \t]+-"
)


def _powershell_here_string_pattern(quote: str, stdin_command: str) -> str:
    # The body ends at the first matching closing marker, even if it isn't piped to stdin.
    return (
        rf"(@{quote}[ \t]*\r?\n)((?:(?!{quote}@)[^\n]*\n)*+)(^{quote}@)"
        rf"(?=[ \t]*\|[ \t]*{stdin_command}(?:[ \t]+#|[ \t]*(?:[|;)\r\n]|\Z)))"
    )


class _PowerShellPreviewLexer(PowerShellLexer):
    # Keep the delimiters and pipeline in the outer lexer; highlight only the payload
    # with the stdin consumer's lexer. This also preserves the original line layout.
    tokens = {  # noqa: RUF012 - Pygments defines lexer rules as a class-level dict.
        "root": [
            *(
                (
                    _powershell_here_string_pattern(quote, stdin_command),
                    bygroups(String.Heredoc, using(lexer), String.Heredoc),
                )
                for quote in ("'", '"')
                for stdin_command, lexer in (
                    (_PYTHON_STDIN, PythonLexer),
                    (_POWERSHELL_STDIN, PowerShellLexer),
                )
            ),
            inherit,
        ],
    }


def shell_syntax_lexer(language: str) -> str | Lexer:
    if language == "powershell":
        return _PowerShellPreviewLexer(stripnl=False, ensurenl=False)
    return language


@dataclass(frozen=True, slots=True)
class SyntaxBlock:
    code: str
    language: str


@dataclass(frozen=True, slots=True)
class _LanguageSpan:
    start: int
    end: int
    language: str


def syntax_language_for_path(path: str) -> str | None:
    path_obj = Path(path)
    if language := _LANGUAGE_BY_EXTENSION.get(path_obj.suffix.casefold()):
        return language
    return _LANGUAGE_BY_NAME.get(path_obj.name.casefold())


def _syntax_language_for_interpreter(interpreter: str | None) -> str | None:
    if interpreter is None:
        return None
    if re.fullmatch(r"(?:python|pypy)(?:\d+(?:\.\d+)*)?", interpreter):
        return "python"
    return _INTERPRETER_LANGUAGE.get(interpreter)


def _language_spans(
    command: str,
    *,
    include_incomplete: bool,
) -> list[_LanguageSpan]:
    spans: list[_LanguageSpan] = []
    for body in shell_heredoc_bodies(command, include_incomplete=include_incomplete):
        language = _syntax_language_for_interpreter(body.stdin_interpreter) or (
            syntax_language_for_path(body.target_path) if body.target_path else None
        )
        if language is None or not command[body.start : body.end].strip():
            continue
        spans.append(_LanguageSpan(body.start, body.end, language))
    for inline in shell_inline_code_spans(command):
        language = _syntax_language_for_interpreter(inline.interpreter)
        if language is None or not command[inline.start : inline.end].strip():
            continue
        spans.append(_LanguageSpan(inline.start, inline.end, language))
    spans.sort(key=lambda span: span.start)
    merged: list[_LanguageSpan] = []
    for span in spans:
        if merged and span.start < merged[-1].end:
            # Prefer earlier (usually heredoc) span on overlap.
            continue
        merged.append(span)
    return merged


def shell_syntax_blocks(
    command: str,
    *,
    shell_language: str,
    include_incomplete: bool = False,
) -> list[SyntaxBlock]:
    if shell_language == "powershell" and re.search(r"""@['"][ \t]*\r?\n""", command):
        # Leave here-strings intact for the PowerShell lexer instead of splitting their
        # contents on POSIX shell syntax.
        return [SyntaxBlock(command.rstrip(), shell_language)]
    language_spans = _language_spans(command, include_incomplete=include_incomplete)
    if not language_spans:
        return [SyntaxBlock(command.rstrip(), shell_language)]

    blocks: list[SyntaxBlock] = []
    cursor = 0
    for span in language_spans:
        if shell_text := command[cursor : span.start].rstrip():
            blocks.append(SyntaxBlock(shell_text, shell_language))
        blocks.append(
            SyntaxBlock(
                command[span.start : span.end].rstrip("\r\n"),
                span.language,
            )
        )
        cursor = span.end
    if shell_text := command[cursor:].rstrip():
        blocks.append(SyntaxBlock(shell_text, shell_language))
    return blocks


def _triple_quoted_inner_span(token_text: str) -> tuple[int, int] | None:
    """Return (start, end) offsets inside a non-f multiline triple-quoted Python string."""
    for quote in ('"""', "'''"):
        quote_index = token_text.find(quote)
        if quote_index == -1 or not token_text.endswith(quote):
            continue
        prefix = token_text[:quote_index].lower()
        if "f" in prefix:
            return None
        inner_start = quote_index + 3
        inner_end = len(token_text) - 3
        if inner_end <= inner_start or "\n" not in token_text[inner_start:inner_end]:
            return None
        return inner_start, inner_end
    return None


_TRIVIAL_TOKEN_TYPES = frozenset(
    {tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.COMMENT}
)


def _prev_significant_token(
    tokens: list[tokenize.TokenInfo],
    index: int,
) -> tuple[int, tokenize.TokenInfo] | None:
    i = index - 1
    while i >= 0:
        if tokens[i].type not in _TRIVIAL_TOKEN_TYPES:
            return i, tokens[i]
        i -= 1
    return None


def _is_shell_command_string(tokens: list[tokenize.TokenInfo], index: int) -> bool:
    """Return True when tokens[index] is the command argument of a shell(...) call."""
    prev = _prev_significant_token(tokens, index)
    if prev is None:
        return False
    prev_idx, prev_tok = prev

    # Positional: shell("""...""")
    if prev_tok.type == tokenize.OP and prev_tok.string == "(":
        callee = _prev_significant_token(tokens, prev_idx)
        return (
            callee is not None and callee[1].type == tokenize.NAME and callee[1].string == "shell"
        )

    # Keyword: shell(..., command="""...""")
    if not (prev_tok.type == tokenize.OP and prev_tok.string == "="):
        return False
    kw = _prev_significant_token(tokens, prev_idx)
    if kw is None or kw[1].type != tokenize.NAME or kw[1].string != "command":
        return False

    # Walk back to the enclosing '(' to verify the callee is `shell`.
    depth = 0
    i = kw[0] - 1
    while i >= 0:
        tok = tokens[i]
        if tok.type == tokenize.OP:
            if tok.string in {")", "]", "}"}:
                depth += 1
            elif tok.string in {"(", "[", "{"}:
                if depth == 0:
                    if tok.string != "(":
                        return False
                    callee = _prev_significant_token(tokens, i)
                    return (
                        callee is not None
                        and callee[1].type == tokenize.NAME
                        and callee[1].string == "shell"
                    )
                depth -= 1
        i -= 1
    return False


def _fill_bash_gaps(
    code: str,
    *,
    start: int,
    end: int,
    heredoc_spans: list[_LanguageSpan],
) -> list[_LanguageSpan]:
    """Fill whole-line interior ranges not claimed by heredoc spans with `bash`."""
    combined: list[_LanguageSpan] = []
    cursor = start
    for span in sorted(heredoc_spans, key=lambda item: item.start):
        if span.start > cursor and code[cursor : span.start].strip():
            combined.append(_LanguageSpan(cursor, span.start, "bash"))
        combined.append(span)
        cursor = max(cursor, span.end)
    if end > cursor and code[cursor:end].strip():
        combined.append(_LanguageSpan(cursor, end, "bash"))
    return combined


def _call_arg(call: ast.Call, pos: int | None, kw: str | None) -> ast.expr | None:
    if kw is not None:
        for keyword in call.keywords:
            if keyword.arg == kw:
                return keyword.value
    if pos is not None and pos < len(call.args):
        return call.args[pos]
    return None


def _is_path_constructor(func: ast.expr) -> bool:
    return (isinstance(func, ast.Name) and func.id == "Path") or (
        isinstance(func, ast.Attribute) and func.attr == "Path"
    )


def _extract_path_str(expr: ast.expr, path_vars: Mapping[str, str]) -> str | None:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value
    if isinstance(expr, ast.Name):
        return path_vars.get(expr.id)
    if isinstance(expr, ast.Call) and _is_path_constructor(expr.func) and expr.args:
        parts: list[str] = []
        for arg in expr.args:
            part = _extract_path_str(arg, path_vars)
            if part is None:
                return None
            parts.append(part)
        return str(Path(*parts))
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div):
        right = _extract_path_str(expr.right, path_vars)
        if right is None:
            return None
        left = _extract_path_str(expr.left, path_vars)
        return str(Path(left, right)) if left is not None else right
    return None


def _extract_open_path(expr: ast.expr, path_vars: Mapping[str, str]) -> str | None:
    if not isinstance(expr, ast.Call):
        return None
    if isinstance(expr.func, ast.Name) and expr.func.id == "open":
        file_arg = _call_arg(expr, 0, "file")
        return _extract_path_str(file_arg, path_vars) if file_arg is not None else None
    if isinstance(expr.func, ast.Attribute) and expr.func.attr == "open":
        return _extract_path_str(expr.func.value, path_vars)
    return None


class _AstStringLanguageCollector(ast.NodeVisitor):
    def __init__(self) -> None:
        self.languages: dict[tuple[int, int], str] = {}
        self._string_vars: dict[str, tuple[int, int]] = {}
        self._path_vars: dict[str, str] = {}
        self._file_vars: dict[str, str] = {}

    def _clear_binding(self, name: str) -> None:
        self._string_vars.pop(name, None)
        self._path_vars.pop(name, None)
        self._file_vars.pop(name, None)

    def _bind_name(self, name: str, value: ast.expr) -> None:
        self._clear_binding(name)
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            self._string_vars[name] = (value.lineno, value.col_offset)
            self._path_vars[name] = value.value
        elif (open_path := _extract_open_path(value, self._path_vars)) is not None:
            self._file_vars[name] = open_path
        elif (path := _extract_path_str(value, self._path_vars)) is not None:
            self._path_vars[name] = path

    def _record_expr(self, expr: ast.expr | None, language: str | None) -> None:
        if expr is None or language is None:
            return
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            self.languages[(expr.lineno, expr.col_offset)] = language
        elif isinstance(expr, ast.Name) and expr.id in self._string_vars:
            self.languages[self._string_vars[expr.id]] = language

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            self._bind_name(node.targets[0].id, node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self.visit(node.value)
            if isinstance(node.target, ast.Name):
                self._bind_name(node.target.id, node.value)

    def _visit_with(self, node: ast.With | ast.AsyncWith) -> None:
        for item in node.items:
            self.visit(item.context_expr)
            if isinstance(item.optional_vars, ast.Name):
                open_path = _extract_open_path(item.context_expr, self._path_vars)
                if open_path is not None:
                    self._clear_binding(item.optional_vars.id)
                    self._file_vars[item.optional_vars.id] = open_path
        for stmt in node.body:
            self.visit(stmt)

    def visit_With(self, node: ast.With) -> None:
        self._visit_with(node)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self._visit_with(node)

    def visit_Call(self, node: ast.Call) -> None:
        self.generic_visit(node)
        func = node.func
        if isinstance(func, ast.Name):
            if func.id == "shell":
                self._record_expr(_call_arg(node, 0, "command"), "bash")
            elif func.id == "write_text_file":
                path_arg = _call_arg(node, 0, "path")
                path = (
                    _extract_path_str(path_arg, self._path_vars) if path_arg is not None else None
                )
                if path is not None:
                    self._record_expr(
                        _call_arg(node, 1, "content"),
                        syntax_language_for_path(path),
                    )
            elif func.id == "edit_file":
                path_arg = _call_arg(node, 0, "path")
                path = (
                    _extract_path_str(path_arg, self._path_vars) if path_arg is not None else None
                )
                language = syntax_language_for_path(path) if path is not None else None
                if language is not None:
                    self._record_expr(_call_arg(node, None, "old_string"), language)
                    self._record_expr(_call_arg(node, None, "new_string"), language)
            return

        if isinstance(func, ast.Attribute):
            if func.attr == "write_text":
                path = _extract_path_str(func.value, self._path_vars)
                if path is not None:
                    self._record_expr(
                        _call_arg(node, 0, "data"),
                        syntax_language_for_path(path),
                    )
            elif func.attr == "write":
                path = _extract_open_path(func.value, self._path_vars)
                if path is None and isinstance(func.value, ast.Name):
                    path = self._file_vars.get(func.value.id)
                if path is not None:
                    self._record_expr(
                        _call_arg(node, 0, None),
                        syntax_language_for_path(path),
                    )


def _ast_string_languages(code: str) -> dict[tuple[int, int], str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {}
    collector = _AstStringLanguageCollector()
    collector.visit(tree)
    return collector.languages


def _heredoc_spans_in_string(
    code: str,
    inner_text: str,
    inner_start: int,
) -> list[_LanguageSpan]:
    heredoc_spans: list[_LanguageSpan] = []
    for body in shell_heredoc_bodies(inner_text, include_incomplete=False):
        language = _syntax_language_for_interpreter(body.stdin_interpreter) or (
            syntax_language_for_path(body.target_path) if body.target_path else None
        )
        if language is None or not inner_text[body.start : body.end].strip():
            continue
        abs_start = inner_start + body.start
        abs_end = inner_start + body.end
        # Only split on whole-line boundaries so outer/inner blocks align cleanly.
        if abs_start > 0 and code[abs_start - 1] != "\n":
            continue
        if abs_end < len(code) and code[abs_end - 1] != "\n":
            continue
        heredoc_spans.append(_LanguageSpan(abs_start, abs_end, language))
    return heredoc_spans


def _python_embedded_spans(code: str) -> list[_LanguageSpan]:
    lines = code.splitlines(keepends=True)
    if not lines:
        return []

    line_starts: list[int] = [0]
    for line in lines:
        line_starts.append(line_starts[-1] + len(line))

    spans: list[_LanguageSpan] = []
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, IndentationError):
        return []

    ast_languages = _ast_string_languages(code)

    for tok_index, tok in enumerate(tokens):
        if tok.type != tokenize.STRING:
            continue
        inner_bounds = _triple_quoted_inner_span(tok.string)
        if inner_bounds is None:
            continue
        tok_start = line_starts[tok.start[0] - 1] + tok.start[1]
        inner_offset, inner_end_offset = inner_bounds
        inner_start = tok_start + inner_offset
        inner_text = tok.string[inner_offset:inner_end_offset]

        utf8_col = len(lines[tok.start[0] - 1][: tok.start[1]].encode("utf-8"))
        detected_language = ast_languages.get((tok.start[0], utf8_col))
        if detected_language is None and _is_shell_command_string(tokens, tok_index):
            detected_language = "bash"

        end_line_index = tok.end[0] - 1
        closing_line_start = line_starts[end_line_index]
        closing_line_end = line_starts[end_line_index + 1]
        interior_start = line_starts[tok.start[0]]

        if detected_language is not None and detected_language != "bash":
            string_spans = (
                [_LanguageSpan(interior_start, closing_line_start, detected_language)]
                if closing_line_start > interior_start
                and code[interior_start:closing_line_start].strip()
                else []
            )
        else:
            heredoc_spans = _heredoc_spans_in_string(code, inner_text, inner_start)
            if detected_language == "bash" and closing_line_start > interior_start:
                string_spans = _fill_bash_gaps(
                    code,
                    start=interior_start,
                    end=closing_line_start,
                    heredoc_spans=heredoc_spans,
                )
            else:
                string_spans = heredoc_spans

        if not string_spans:
            continue

        spans.extend(string_spans)
        # Isolate the closing triple-quote line as plain text so its closing quotes
        # do not re-open a string in Pygments for subsequent Python lines.
        if closing_line_start >= string_spans[-1].end and closing_line_end > closing_line_start:
            spans.append(_LanguageSpan(closing_line_start, closing_line_end, "text"))

    spans.sort(key=lambda span: span.start)
    merged: list[_LanguageSpan] = []
    for span in spans:
        if merged and span.start < merged[-1].end:
            continue
        merged.append(span)
    return merged


def python_syntax_blocks(
    code: str,
    *,
    language: str = "python",
) -> list[SyntaxBlock]:
    """Split Python source when triple-quoted strings contain embedded code or heredocs."""
    embedded_spans = _python_embedded_spans(code)
    if not embedded_spans:
        return [SyntaxBlock(code.rstrip(), language)]

    blocks: list[SyntaxBlock] = []
    cursor = 0
    for span in embedded_spans:
        if outer_text := code[cursor : span.start].rstrip("\r\n"):
            blocks.append(SyntaxBlock(outer_text, language))
        if inner_text := code[span.start : span.end].rstrip("\r\n"):
            blocks.append(SyntaxBlock(inner_text, span.language))
        cursor = span.end
    if tail_text := code[cursor:].rstrip():
        blocks.append(SyntaxBlock(tail_text, language))
    return blocks
