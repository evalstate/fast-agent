#!/usr/bin/env python3

from __future__ import annotations

import ast
import inspect
import os
import re
import sys
import types
from pathlib import Path
from typing import Any, get_args, get_origin

from pydantic_core import PydanticUndefined

DOCS_ROOT = Path(__file__).resolve().parent
GENERATED_DIR = DOCS_ROOT / "docs" / "_generated"
SHARED_RESOURCES_DIR = DOCS_ROOT.parent / "src" / "fast_agent" / "resources" / "shared"
SIGNATURE_MAX_WIDTH = 88


def _find_fast_agent_repo() -> Path:
    """
    Locate the local fast-agent repo checkout.

    Search order:
    1. FAST_AGENT_REPO_PATH environment variable
    2. Parent directory (the normal in-repo `docs/` layout)
    """
    candidates: list[Path] = []

    repo_override = os.getenv("FAST_AGENT_REPO_PATH")
    if repo_override:
        candidates.append(Path(repo_override))

    # Normal layout: fast-agent/docs/generate_reference_docs.py
    candidates.append(DOCS_ROOT.parent)

    for candidate in candidates:
        candidate = candidate.resolve()
        expected = candidate / "src" / "fast_agent" / "llm" / "model_factory.py"
        if expected.exists():
            return candidate

    raise SystemExit(
        "Could not locate fast-agent source.\n"
        "Set FAST_AGENT_REPO_PATH to the fast-agent repo root (the directory containing `src/fast_agent`)."
    )


def _try_enable_fast_agent_import(repo_root: Path) -> None:
    """
    Best-effort enable imports from a local `fast-agent` checkout.

    Some generated references (e.g. RequestParams field docs) require importing fast_agent,
    which may fail if the docs environment doesn't have runtime deps installed.
    """
    src_root = repo_root / "src"
    if src_root.exists():
        sys.path.insert(0, str(src_root))
    sys.path.insert(0, str(repo_root))


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _md_code(lang: str, code: str) -> str:
    return f"```{lang}\n{code.rstrip()}\n```\n"


def _clean_signature_text(text: str) -> str:
    return (
        text.replace("collections.abc.Callable", "Callable")
        .replace("collections.abc.Coroutine", "Coroutine")
        .replace("pathlib._local.Path", "pathlib.Path")
        .replace("typing.Any", "Any")
        .replace("\"'BatchBackend'\"", "BatchBackend")
    )


def _normalize_signature_text(signature: str) -> str:
    """Normalize Python-version-specific details in inspect signature output."""
    return _clean_signature_text(signature)


def _format_type(annotation: object) -> str:
    """Format type annotations for stable, readable generated docs."""
    if annotation is None or annotation is types.NoneType:
        return "None"
    if annotation is Any:
        return "Any"

    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is types.UnionType or str(origin) == "typing.Union":
        parts = [_format_type(arg) for arg in args]
        return " | ".join(
            [part for part in parts if part != "None"] + [part for part in parts if part == "None"]
        )
    if str(origin) == "typing.Literal":
        values = [repr(arg) if isinstance(arg, str) else _format_type(arg) for arg in args]
        return f"Literal[{', '.join(values)}]"
    if origin is not None:
        origin_name = _format_type(origin)
        if args:
            return f"{origin_name}[{', '.join(_format_type(arg) for arg in args)}]"
        return origin_name
    if isinstance(annotation, str):
        return annotation

    name = getattr(annotation, "__qualname__", None) or getattr(annotation, "__name__", None)
    module = getattr(annotation, "__module__", None)
    if name:
        if module and module not in {"builtins", "typing", "types"}:
            return f"{module}.{name}".replace("pathlib._local.Path", "pathlib.Path")
        return name.replace("NoneType", "None")
    return str(annotation).replace("typing.", "").replace("NoneType", "None")


def _wrap_workflow_return_annotation(text: str) -> str:
    return text.replace(
        "Callable[[Callable[~P, Coroutine[Any, Any, +R]]], Callable[~P, Coroutine[Any, Any, +R]]]",
        "Callable[\n"
        "    [Callable[~P, Coroutine[Any, Any, +R]]],\n"
        "    Callable[~P, Coroutine[Any, Any, +R]],\n"
        "]",
    )


def _compact_signature_defaults(sig: inspect.Signature) -> inspect.Signature:
    params = []
    for param in sig.parameters.values():
        default = param.default
        if isinstance(default, str) and ("\n" in default or len(default) > 60):
            param = param.replace(default="...")
        params.append(param)
    return sig.replace(parameters=params)


def _render_signature(name: str, sig: inspect.Signature) -> str:
    # The callable name is prepended after rendering.
    width = max(1, SIGNATURE_MAX_WIDTH - len(name))
    if sys.version_info >= (3, 13):
        return sig.format(max_width=width)

    # Python 3.12 lacks Signature.format. Wrap whole parameters so commas
    # inside annotations and defaults stay intact.
    text = str(sig)
    if len(text) <= width or not sig.parameters:
        return text

    parts = []
    keyword_only = False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.KEYWORD_ONLY and not keyword_only:
            parts.append("*")
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.KEYWORD_ONLY):
            keyword_only = True
        parts.append(str(param))
    positional_only = sum(
        p.kind == inspect.Parameter.POSITIONAL_ONLY for p in sig.parameters.values()
    )
    if positional_only:
        parts.insert(positional_only, "/")
    suffix = str(sig.replace(parameters=[])).removeprefix("()")
    return "(\n" + "".join(f"    {part},\n" for part in parts) + ")" + suffix


def _format_signature(name: str, func: Any) -> str:
    sig = _render_signature(name, _compact_signature_defaults(inspect.signature(func)))
    sig = _wrap_workflow_return_annotation(_clean_signature_text(sig))
    return f"{name}{sig}"


def _field_default_text(field_info: Any) -> str:
    if field_info.default_factory is not None:
        factory = field_info.default_factory
        if factory is list:
            return "`[]`"
        if factory is dict:
            return "`{}`"
        name = getattr(factory, "__name__", "factory")
        return f"`<factory: {name}>`"

    default = field_info.default
    if default is PydanticUndefined:
        return "`required`"
    if default is None:
        return "`None`"
    return f"`{default!r}`"


def generate_workflows_reference() -> str:
    from fast_agent.core.fastagent import FastAgent

    fast = FastAgent("docs-reference")

    workflows: list[tuple[str, Any]] = [
        ("chain", fast.chain),
        ("parallel", fast.parallel),
        ("evaluator_optimizer", fast.evaluator_optimizer),
        ("router", fast.router),
        ("orchestrator", fast.orchestrator),
        ("iterative_planner", fast.iterative_planner),
        ("maker", fast.maker),
    ]

    lines: list[str] = []
    lines.append("<!--\n")
    lines.append("  GENERATED FILE — DO NOT EDIT.\n")
    lines.append("  Source: generate_reference_docs.py\n")
    lines.append("-->\n\n")
    lines.append("## Workflow Decorators (Generated)\n\n")
    lines.append(
        "These signatures are generated from the installed `fast_agent` package to prevent drift.\n\n"
    )

    for name, method in workflows:
        lines.append(f"### `{name}`\n\n")
        lines.append(_md_code("python", _format_signature(f"fast.{name}", method)))

    return "".join(lines)


def generate_request_params_reference() -> str:
    from fast_agent.types import RequestParams

    lines: list[str] = []
    lines.append("<!--\n")
    lines.append("  GENERATED FILE — DO NOT EDIT.\n")
    lines.append("  Source: generate_reference_docs.py\n")
    lines.append("-->\n\n")
    lines.append("### Available `RequestParams` Fields (Generated)\n\n")
    lines.append("| Field | Type | Default | Description |\n")
    lines.append("| --- | --- | --- | --- |\n")

    for field_name, field_info in RequestParams.model_fields.items():
        type_str = _format_type(field_info.annotation)
        default_str = _field_default_text(field_info)

        desc = (field_info.description or "").replace("\n", " ").strip()
        lines.append(f"| `{field_name}` | `{type_str}` | {default_str} | {desc} |\n")

    return "".join(lines)


def generate_streaming_timeout_defaults() -> str:
    from fast_agent.types import RequestParams

    description = RequestParams.model_fields["streaming_timeout"].description
    assert description is not None
    return (
        "<!-- GENERATED FILE — DO NOT EDIT. Source: generate_reference_docs.py -->\n\n"
        + description
        + "\n"
    )


def _signature_without_self(func: Any) -> inspect.Signature:
    sig = _compact_signature_defaults(inspect.signature(func))
    params = list(sig.parameters.values())
    if params and params[0].name == "self":
        sig = sig.replace(parameters=params[1:])
    return sig


def _format_method_signature(name: str, func: Any) -> str:
    sig = _render_signature(name, _signature_without_self(func))
    text = _clean_signature_text(sig)
    text = re.sub(r" -> \"'([^']+)'\"", r" -> \1", text)
    text = re.sub(r": '([^']+)'", r": \1", text)
    text = re.sub(r" -> '([^']+)'", r" -> \1", text)
    return f"{name}{text}"


def generate_fastagent_harness_method_reference() -> str:
    from fast_agent.core.fastagent import FastAgent

    lines: list[str] = []
    lines.append("<!--\n")
    lines.append("  GENERATED FILE — DO NOT EDIT.\n")
    lines.append("  Source: generate_reference_docs.py\n")
    lines.append("-->\n\n")
    lines.append("#### `harness()`\n\n")
    lines.append(_md_code("python", _format_method_signature("fast.harness", FastAgent.harness)))
    lines.append(
        "Creates a headless `AgentHarness` for typed, session-oriented Python usage.\n"
        "The harness uses the same initialization path as `run()` but does not enter the\n"
        "TUI, CLI message/prompt-file modes, MCP server mode, or ACP server mode.\n"
        "On startup, it loads AgentCards from the active fast-agent home's `agent-cards/`\n"
        "directory when that directory exists and contains cards.\n\n"
    )
    lines.append("| Parameter | Type | Default | Description |\n")
    lines.append("|-----------|------|---------|-------------|\n")
    lines.append(
        "| `model` | `str \\| None` | `None` | Optional global model override, similar to the CLI `--model` override |\n"
    )
    lines.append(
        "| `environment` | `ShellEnvironment \\| None` | `None` | Optional shell environment override for `harness.shell(...)` and `session.shell(...)`; environments that also implement `EnvironmentFilesystem` back model-facing file tools |\n"
    )
    return "".join(lines)


def generate_harness_reference() -> str:
    from fast_agent.core.harness import (
        HARNESS_SESSION_ID_MAX_LENGTH,
        HARNESS_SESSION_ID_PATTERN,
        AgentHarness,
        HarnessSession,
        HarnessSessions,
    )

    lines: list[str] = []
    lines.append("<!--\n")
    lines.append("  GENERATED FILE — DO NOT EDIT.\n")
    lines.append("  Source: generate_reference_docs.py\n")
    lines.append("-->\n\n")
    lines.append("## AgentHarness Class\n\n")
    lines.append(
        "`AgentHarness` is an async context manager returned by `FastAgent.harness()`.\n\n"
    )
    lines.append(
        _md_code(
            "python",
            "from fast_agent import AgentHarness\n\n\nasync with fast.harness() as harness:\n    typed: AgentHarness = harness",
        )
    )
    lines.append("### Properties\n\n")
    lines.append("| Property | Type | Description |\n")
    lines.append("|----------|------|-------------|\n")
    lines.append("| `sessions` | `HarnessSessions` | Session manager for the running harness |\n")
    lines.append(
        "| `environment` | `ShellEnvironment` | Shell environment used by the running harness; may also implement `EnvironmentFilesystem` for model-facing file tools |\n\n"
    )
    lines.append("### Methods\n\n")
    lines.append("#### `session()`\n\n")
    lines.append(
        _md_code(
            "python", f"await {_format_method_signature('harness.session', AgentHarness.session)}"
        )
    )
    lines.append(
        "Returns an existing session or creates one by delegating to\n"
        "`harness.sessions.get_or_create()`.\n\n"
    )
    lines.append("#### `shell()`\n\n")
    lines.append(
        _md_code("python", f"await {_format_method_signature('harness.shell', AgentHarness.shell)}")
    )
    lines.append(
        "Runs a shell command through the harness shell environment and returns a\n"
        "`ShellExecutionResult` with `stdout`, `stderr`, and `exit_code`. This is\n"
        "programmatic shell access: it does not create a session and does not add\n"
        "the command or output to chat history.\n\n"
    )

    lines.append("## HarnessSessions Class\n\n")
    lines.append(
        "Manager for harness sessions. When `session_history` is enabled, creating a\n"
        "session also creates or loads `home/sessions/<session_id>/`.\n\n"
    )
    lines.append(
        _md_code(
            "python",
            "\n".join(
                [
                    'session = await harness.sessions.get("demo")',
                    'session = await harness.sessions.create("demo")',
                    'session = await harness.sessions.get_or_create("demo")',
                    'await harness.sessions.delete("demo")',
                ]
            ),
        )
    )
    lines.append("Session ID rules:\n\n")
    lines.append('- `None` means `"default"`;\n')
    lines.append("- strings are stripped;\n")
    lines.append("- empty strings raise `ValueError`;\n")
    lines.append(f"- IDs must be 1-{HARNESS_SESSION_ID_MAX_LENGTH} characters;\n")
    lines.append("- IDs must start and end with a letter or digit;\n")
    lines.append("- IDs may contain only letters, digits, dashes, and underscores.\n\n")
    lines.append(
        f"Generated from `HARNESS_SESSION_ID_PATTERN`: `{HARNESS_SESSION_ID_PATTERN.pattern}`.\n\n"
    )
    lines.append("| Method | Signature | Behavior |\n")
    lines.append("|--------|-----------|----------|\n")
    get_signature = _escape_table(_format_method_signature("get", HarnessSessions.get))
    create_signature = _escape_table(_format_method_signature("create", HarnessSessions.create))
    get_or_create_signature = _escape_table(
        _format_method_signature("get_or_create", HarnessSessions.get_or_create)
    )
    delete_signature = _escape_table(_format_method_signature("delete", HarnessSessions.delete))
    lines.append(
        f"| `get` | `{get_signature}` | Return an existing session. Raises if missing. |\n"
    )
    lines.append(
        f"| `create` | `{create_signature}` | Create a session. Raises if it already exists. |\n"
    )
    lines.append(
        f"| `get_or_create` | `{get_or_create_signature}` | Return an existing session or create it. |\n"
    )
    lines.append(
        f"| `delete` | `{delete_signature}` | Delete a session if present; missing sessions are ignored. |\n\n"
    )

    lines.append("## HarnessSession Class\n\n")
    lines.append("A stable session backed by one owned `AgentInstance`.\n\n")
    lines.append("### Properties\n\n")
    lines.append("| Property | Type | Description |\n")
    lines.append("|----------|------|-------------|\n")
    lines.append("| `id` | `str` | Normalized session ID |\n")
    lines.append(
        "| `default_agent_name` | `str \\| None` | Session default agent used when calls omit `agent_name` |\n\n"
    )
    lines.append("### Methods\n\n")
    session_methods = [
        ("send", HarnessSession.send),
        ("generate", HarnessSession.generate),
        ("structured", HarnessSession.structured),
        ("structured_schema", HarnessSession.structured_schema),
        ("clear", HarnessSession.clear),
        ("shell", HarnessSession.shell),
        ("delete", HarnessSession.delete),
    ]
    lines.append(
        _md_code(
            "python",
            "\n\n".join(
                f"await {_format_method_signature(f'session.{name}', method)}"
                for name, method in session_methods
            ),
        )
    )
    lines.append("Calls resolve their target agent in this order:\n\n")
    lines.append("1. explicit per-call `agent_name`;\n")
    lines.append("2. the session `default_agent_name`;\n")
    lines.append("3. the app default agent.\n\n")
    lines.append(
        "`clear()` clears only the resolved target agent, not every agent in the session.\n\n"
    )
    lines.append(
        "`shell()` returns `ShellExecutionResult` with `stdout`, `stderr`, and\n"
        "`exit_code`. It does not add the command or output to chat history, but it\n"
        "is serialized with other operations on the same `HarnessSession`.\n\n"
    )
    lines.append("### Session lifecycle and concurrency\n\n")
    lines.append(
        "- the same session ID returns the same `HarnessSession` object and the same owned\n"
        "  `AgentInstance`;\n"
        "- different session IDs receive isolated `AgentInstance` objects;\n"
        "- when `session_history` is enabled, session IDs map to persisted\n"
        "  `home/sessions/<session_id>/` directories and existing histories\n"
        "  are hydrated on creation;\n"
        "- deleting a session disposes its instance;\n"
        "- deleting a session removes its persisted session folder when persistence is enabled;\n"
        "- exiting the harness context disposes all remaining session instances;\n"
        "- deleted `HarnessSession` objects are closed.\n\n"
    )
    lines.append("Concurrent operations on the same `HarnessSession` are rejected:\n\n")
    lines.append(
        _md_code(
            "text",
            "RuntimeError: Session 'support-123' is already running generate; start another session for parallel conversation branches.",
        )
    )
    lines.append("Deleting an active session is also rejected:\n\n")
    lines.append(
        _md_code(
            "text",
            "RuntimeError: Session 'support-123' is running generate; wait before deleting it.",
        )
    )
    return "".join(lines)


def _format_constructor_signature(name: str, cls: Any) -> str:
    return _format_method_signature(name, cls.__init__)


def generate_extension_reference() -> str:
    from fast_agent.integrations.gepa import (
        FastAgentBatchEvaluator,
        FastAgentReflectionLM,
        FastAgentRowWiseBatchAdapter,
        FastAgentSingleTaskAdapter,
        RowWiseEvaluationRun,
        RowWiseScore,
        SingleTaskEvaluationRun,
        gepa_api_trackio_kwargs,
        gepa_numeric_metrics,
        gepa_trackio_init_kwargs,
        make_gepa_tracking_config,
        make_gepa_trackio_dashboard,
        safe_trackio_log,
    )

    lines: list[str] = []
    lines.append("<!--\n")
    lines.append("  GENERATED FILE — DO NOT EDIT.\n")
    lines.append("  Source: generate_reference_docs.py\n")
    lines.append("-->\n\n")

    lines.append("## GEPA integration adapters\n\n")
    lines.append(
        "Import GEPA helpers from `fast_agent.integrations.gepa`. These adapters keep\n"
        "fast-agent responsible for batch execution, artifact paths, and reflection LM\n"
        "calls while leaving scoring policy in your evaluator code.\n\n"
    )

    lines.append("### `FastAgentReflectionLM`\n\n")
    lines.append(
        "Synchronous language-model callable for GEPA reflection calls backed by\n"
        "`fast-agent go`. It writes prompt, request, response, timing, stdout/stderr,\n"
        "error, and usage artifacts under `audit_dir`.\n\n"
    )
    lines.append(
        _md_code(
            "python", _format_constructor_signature("FastAgentReflectionLM", FastAgentReflectionLM)
        )
    )
    lines.append(
        _md_code(
            "python",
            _format_method_signature("reflection_lm.__call__", FastAgentReflectionLM.__call__),
        )
    )

    lines.append("### `FastAgentBatchEvaluator`\n\n")
    lines.append(
        "Aggregate GEPA evaluator for `gepa.optimize_anything.optimize_anything`: one\n"
        "candidate runs one full fast-agent batch and returns one `(score, side_info)`\n"
        "pair. Use this when the primary metric is corpus-level.\n\n"
    )
    lines.append(
        _md_code(
            "python",
            _format_constructor_signature("FastAgentBatchEvaluator", FastAgentBatchEvaluator),
        )
    )
    lines.append(
        _md_code(
            "python",
            _format_method_signature("evaluator.__call__", FastAgentBatchEvaluator.__call__),
        )
    )

    lines.append("### `FastAgentSingleTaskAdapter`\n\n")
    lines.append(
        "`optimize_anything()`-friendly evaluator for one fast-agent task at a\n"
        "time. It runs a batch of one, records the same candidate artifacts,\n"
        "`results.jsonl`, summary, and telemetry files as larger batch evals, and\n"
        "exposes evaluation metrics for `FastAgentGEPATrackioCallback`. Use this\n"
        "when you want the simple `candidate -> score + side_info` API without\n"
        "building a JSONL dataset first.\n\n"
    )
    lines.append(
        _md_code(
            "python",
            _format_constructor_signature("FastAgentSingleTaskAdapter", FastAgentSingleTaskAdapter),
        )
    )
    lines.append(
        _md_code(
            "python",
            _format_method_signature(
                "FastAgentSingleTaskAdapter.prompt", FastAgentSingleTaskAdapter.prompt
            ),
        )
    )
    lines.append(
        _md_code(
            "python",
            _format_method_signature("adapter.__call__", FastAgentSingleTaskAdapter.__call__),
        )
    )

    lines.append("### `FastAgentRowWiseBatchAdapter`\n\n")
    lines.append(
        "Lower-level GEPA adapter protocol implementation for `gepa.api.optimize`: GEPA\n"
        "supplies minibatches of input rows, fast-agent runs each minibatch through\n"
        "`BatchRunner`, and your `row_scorer` returns one score/trajectory per row.\n\n"
    )
    lines.append(
        _md_code(
            "python",
            _format_constructor_signature(
                "FastAgentRowWiseBatchAdapter", FastAgentRowWiseBatchAdapter
            ),
        )
    )
    lines.append(
        _md_code(
            "python",
            _format_method_signature("adapter.evaluate", FastAgentRowWiseBatchAdapter.evaluate),
        )
    )
    lines.append(
        _md_code(
            "python",
            _format_method_signature(
                "adapter.make_reflective_dataset",
                FastAgentRowWiseBatchAdapter.make_reflective_dataset,
            ),
        )
    )

    lines.append("### `RowWiseScore`\n\n")
    lines.append(
        "`row_scorer` may return `RowWiseScore`, a bare float, `(score, trajectory)`,\n"
        "or `(score, trajectory, objective_scores)`. `objective_scores` values should\n"
        "be higher-is-better because GEPA uses them for frontier tracking.\n\n"
    )
    lines.append(_md_code("python", _format_constructor_signature("RowWiseScore", RowWiseScore)))

    lines.append("### `RowWiseEvaluationRun`\n\n")
    lines.append(
        "Metadata passed to each `row_scorer` call for the current minibatch evaluation.\n\n"
    )
    lines.append(
        _md_code(
            "python", _format_constructor_signature("RowWiseEvaluationRun", RowWiseEvaluationRun)
        )
    )

    lines.append("### `SingleTaskEvaluationRun`\n\n")
    lines.append(
        "Metadata passed to a single-task scorer, including the candidate directory,\n"
        "one-row input file, `BatchRunResult`, and `CandidateRun`.\n\n"
    )
    lines.append(
        _md_code(
            "python",
            _format_constructor_signature("SingleTaskEvaluationRun", SingleTaskEvaluationRun),
        )
    )

    lines.append("### Trackio helpers\n\n")
    lines.append(
        "Trackio helpers provide fast-agent defaults for GEPA dashboards. Use\n"
        "`gepa_trackio_init_kwargs()` when your script initializes Trackio, use\n"
        "`gepa_api_trackio_kwargs()` with `gepa.api.optimize()`, and use\n"
        "`make_gepa_trackio_dashboard()` or `make_gepa_tracking_config()` with\n"
        "`optimize_anything()`.\n\n"
    )
    for name, func in (
        ("gepa_trackio_init_kwargs", gepa_trackio_init_kwargs),
        ("gepa_api_trackio_kwargs", gepa_api_trackio_kwargs),
        ("make_gepa_tracking_config", make_gepa_tracking_config),
        ("make_gepa_trackio_dashboard", make_gepa_trackio_dashboard),
    ):
        lines.append(_md_code("python", _format_method_signature(name, func)))

    lines.append("### Evaluator metric helpers\n\n")
    lines.append(
        "`gepa_numeric_metrics()` flattens `side_info['scores']`,\n"
        "`side_info['score_details']`, and `side_info['raw_metrics']` into\n"
        "Trackio-friendly numeric metrics. `safe_trackio_log()` logs them without\n"
        "making Trackio a hard dependency of evaluator code.\n\n"
    )
    lines.append(
        _md_code("python", _format_method_signature("gepa_numeric_metrics", gepa_numeric_metrics))
    )
    lines.append(_md_code("python", _format_method_signature("safe_trackio_log", safe_trackio_log)))

    return "".join(lines)


def _env_name(setting_path: str) -> str:
    return setting_path.upper().replace(".", "__")


def _escape_table(value: object) -> str:
    text = str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def _type_name(annotation: object) -> str:
    return (
        str(annotation)
        .replace("typing.", "")
        .replace("types.", "")
        .replace("<class '", "")
        .replace("'>", "")
    )


def _default_text(default: object) -> str:
    if isinstance(default, str):
        return f"`{default}`"
    return f"`{default}`"


def _yaml_scalar(value: object) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if value is None:
        return "null"
    if isinstance(value, str):
        return repr(value)
    return str(value)


def _yaml_default_text(default: object) -> str:
    return f"`{_yaml_scalar(default)}`"


_COMPACTION_SNIPPET_COMMENTS = {
    "auto": "automatically compact when the threshold is crossed",
    "threshold": "context-window fraction that triggers compaction; unset: model default",
    "keep_turns": "recent turns kept verbatim after compaction",
    "strategy": "auto: provider-native where supported; client: always summarize",
    "prompt": "built-in prompt; set inline text or a relative file path",
}


def generate_compaction_config_snippet() -> str:
    """Generate the config snippet from CompactionSettings defaults."""
    from fast_agent.config import CompactionSettings

    fields = CompactionSettings.model_fields
    lines: list[str] = []
    lines.append("<!--\n")
    lines.append("  GENERATED FILE — DO NOT EDIT.\n")
    lines.append("  Source: generate_reference_docs.py / fast_agent.config.CompactionSettings\n")
    lines.append("-->\n\n")
    lines.append("```yaml\n")
    lines.append("compaction:\n")
    for field_name, field in fields.items():
        default = field.default
        if default is PydanticUndefined:
            continue
        value = _yaml_scalar(default)
        comment = _COMPACTION_SNIPPET_COMMENTS[field_name]
        key = f"{field_name}:"
        if default is None:
            lines.append(f"  # {key:<13} {value:<5} # {comment}\n")
        else:
            lines.append(f"  {key:<13} {value:<5} # {comment}\n")
    lines.append("```\n")
    return "".join(lines)


def generate_cache_warm_config_snippet() -> str:
    """Generate prompt-cache warming defaults from the settings model."""
    from fast_agent.config import CacheWarmSettings

    lines = [
        "<!-- GENERATED FILE — DO NOT EDIT. Source: CacheWarmSettings -->\n\n",
        "```yaml\ncache_warm:\n",
    ]
    for name, value in CacheWarmSettings().model_dump().items():
        prefix = "# " if value is None else ""
        lines.append(f"  {prefix}{name}: {_yaml_scalar(value)}\n")
    lines.append("```\n")
    return "".join(lines)


def generate_cache_warm_settings_reference() -> str:
    """Generate the prompt-cache warming table from settings field descriptions."""
    from fast_agent.config import CacheWarmSettings

    lines = [
        "<!-- GENERATED FILE — DO NOT EDIT. Source: CacheWarmSettings -->\n\n",
        "| Setting | Default | Description |\n",
        "| --- | --- | --- |\n",
    ]
    for name, field in CacheWarmSettings.model_fields.items():
        lines.append(
            f"| `cache_warm.{name}` | {_yaml_default_text(field.default)} | "
            f"{_escape_table(field.description or '')} |\n"
        )
    return "".join(lines)


def generate_ptc_model_defaults_snippet() -> str:
    """Generate the bundled catalog's PTC defaults, not runtime overlay models."""
    from fast_agent.llm.model_database import ModelDatabase

    models = {name for name, params in ModelDatabase.MODELS.items() if params.ptc_enabled}
    exceptions = sorted(
        (f"{provider.value}.{name}", params.ptc_enabled)
        for (provider, name), params in ModelDatabase._PROVIDER_MODEL_OVERRIDES.items()
        if params.ptc_enabled != (name in models)
    )
    lines = [
        "<!-- GENERATED FILE — DO NOT EDIT. Source: ModelParameters.ptc_enabled -->\n\n",
        (
            "PTC defaults to **on** for these catalog model IDs, including aliases that resolve "
            "to them:\n\n"
        ),
    ]
    lines.extend(f"- `{name}`\n" for name in sorted(models))
    if exceptions:
        lines.append("\nProvider-specific defaults override the list above:\n\n")
        for route, enabled in exceptions:
            lines.append(f"- `{route}`: **{'on' if enabled else 'off'}**\n")
    lines.append(
        "\nOther models default to **off**. Model defaults apply only in supported local POSIX "
        "environments; unsupported environments fall back to direct tools.\n"
    )
    return "".join(lines)


def generate_ptc_config_snippet() -> str:
    """Generate bundled PTC defaults from the settings model."""
    from fast_agent.config import ProgrammaticToolCallingSettings

    lines = [
        "<!-- GENERATED FILE — DO NOT EDIT. Source: ProgrammaticToolCallingSettings -->\n\n",
        "```yaml\nptc:\n",
    ]
    for name, value in ProgrammaticToolCallingSettings().model_dump().items():
        lines.append(f"  {name}: {_yaml_scalar(value)}\n")
    lines.append("```\n")
    return "".join(lines)


def generate_session_history_config_snippet() -> str:
    """Generate session history defaults from the settings model."""
    from fast_agent.config import Settings

    fields = Settings.model_fields
    return (
        "<!-- GENERATED FILE — DO NOT EDIT. Source: Settings -->\n\n"
        "```yaml\n"
        f"session_history: {_yaml_scalar(fields['session_history'].default)}\n"
        f"session_history_window: {_yaml_scalar(fields['session_history_window'].default)}\n"
        "```\n"
    )


def generate_copilot_config_snippet() -> str:
    """Generate Copilot defaults from the settings model."""
    from fast_agent.config import CopilotSettings

    lines = [
        "<!-- GENERATED FILE — DO NOT EDIT. Source: CopilotSettings -->\n\n",
        "```yaml\ncopilot:\n",
    ]
    for name, field in CopilotSettings.model_fields.items():
        lines.append(f"  {name}: {_yaml_scalar(field.default)}\n")
    lines.append("```\n")
    return "".join(lines)


def generate_compaction_settings_reference() -> str:
    """Generate the compaction settings table from CompactionSettings fields."""
    from fast_agent.config import CompactionSettings

    lines: list[str] = []
    lines.append("<!--\n")
    lines.append("  GENERATED FILE — DO NOT EDIT.\n")
    lines.append("  Source: generate_reference_docs.py / fast_agent.config.CompactionSettings\n")
    lines.append("-->\n\n")
    lines.append("| Setting | Default | Description |\n")
    lines.append("| --- | --- | --- |\n")

    for field_name, field in CompactionSettings.model_fields.items():
        default = field.default
        if default is PydanticUndefined:
            default_text = "`required`"
        else:
            default_text = _yaml_default_text(default)
        description = field.description or ""
        lines.append(
            f"| `compaction.{field_name}` | {default_text} | {_escape_table(description)} |\n"
        )

    return "".join(lines)


def _field_examples_text(field: Any) -> str:
    examples = getattr(field, "examples", None)
    if not examples:
        return ""
    return ", ".join(f"`{_escape_table(_yaml_scalar(example))}`" for example in examples)


def _environment_model_fields_table(title: str, model: Any) -> str:
    lines: list[str] = []
    lines.append(f"### {title}\n\n")
    lines.append("| Field | Type | Default | Description | Examples |\n")
    lines.append("| --- | --- | --- | --- | --- |\n")
    for field_name, field in model.model_fields.items():
        alias = field.alias if isinstance(field.alias, str) else None
        display_name = alias or field_name
        description = field.description or ""
        lines.append(
            f"| `{display_name}` | `{_escape_table(_format_type(field.annotation))}` | "
            f"{_field_default_text(field)} | {_escape_table(description)} | "
            f"{_field_examples_text(field)} |\n"
        )
    lines.append("\n")
    return "".join(lines)


def generate_execution_environments_internal_resource() -> str:
    """Generate internal-resource guidance for execution environment config from schema annotations."""
    from fast_agent.tools.environment_config import (
        CustomEnvironmentSpec,
        DockerEnvironmentSpec,
        EnvironmentMountSpec,
        HuggingFaceBucketMountSpec,
        HuggingFaceEnvironmentSpec,
        HuggingFaceVolumeMountSpec,
        LocalEnvironmentSpec,
    )

    lines: list[str] = []
    lines.append("<!--\n")
    lines.append("  GENERATED FILE — DO NOT EDIT.\n")
    lines.append("  Source: generate_reference_docs.py / fast_agent.tools.environment_config\n")
    lines.append("-->\n\n")
    lines.append("# Execution Environment Configuration\n\n")
    lines.append(
        "Use this resource when creating or editing `fast-agent.yaml` named execution "
        "environments. The field reference below is generated from the Pydantic config "
        "models so schema changes are reflected here.\n\n"
    )
    lines.append("## Top-Level Shape\n\n")
    lines.append("```yaml\n")
    lines.append("default_environment: local\n\n")
    lines.append("environments:\n")
    lines.append("  local:\n")
    lines.append("    type: local\n")
    lines.append("    cwd: .\n\n")
    lines.append("  ubuntu:\n")
    lines.append("    type: docker\n")
    lines.append("    image: ubuntu:24.04\n")
    lines.append("    cwd: /workspace\n")
    lines.append("    mounts:\n")
    lines.append("      - source: .\n")
    lines.append("        target: /workspace\n")
    lines.append("        mode: rw\n\n")
    lines.append("  hf-gpu:\n")
    lines.append("    type: huggingface\n")
    lines.append("    image: python:3.12\n")
    lines.append("    flavor: cpu-basic\n")
    lines.append("    cwd: /workspace\n")
    lines.append("    volume_mounts:\n")
    lines.append("      - hf://buckets/username/my-bucket:/workspace:rw\n")
    lines.append("      - hf://datasets/username/reference-data:/data:ro\n")
    lines.append("```\n\n")
    lines.append("## Rules\n\n")
    lines.append("- `local` is always available implicitly.\n")
    lines.append("- `default_environment` must name `local` or a configured environment.\n")
    lines.append("- Environment names starting with `_` are reserved.\n")
    lines.append("- Environment specs reject unknown fields.\n")
    lines.append("- Docker specs require exactly one of `image` or `container`.\n")
    lines.append(
        "- Docker mount sources are resolved against the workspace root; use `mounts`, "
        "not volume flags in `docker_args`.\n"
    )
    lines.append(
        "- Hugging Face `volume_mounts` use `hf://[models|datasets|spaces|buckets]/"
        "namespace/name[/path]:/mount/path[:ro|:rw]`; omitted type defaults to models.\n"
    )
    lines.append(
        "- Hugging Face Sandbox pooling (`SandboxPool`) is not exposed in `fast-agent.yaml`; "
        "use a custom environment adapter for pooled sandbox lifecycle.\n"
    )
    lines.append("- Put tokens/secrets in `fast-agent.secrets.yaml` or environment variables.\n\n")
    lines.append("## Field Reference\n\n")
    lines.append(_environment_model_fields_table("Local Environment", LocalEnvironmentSpec))
    lines.append(_environment_model_fields_table("Docker Environment", DockerEnvironmentSpec))
    lines.append(_environment_model_fields_table("Docker Mount", EnvironmentMountSpec))
    lines.append(
        _environment_model_fields_table("Hugging Face Environment", HuggingFaceEnvironmentSpec)
    )
    lines.append(
        _environment_model_fields_table("Hugging Face Volume Mount", HuggingFaceVolumeMountSpec)
    )
    lines.append(
        _environment_model_fields_table(
            "Hugging Face Bucket Mount Shorthand",
            HuggingFaceBucketMountSpec,
        )
    )
    lines.append(_environment_model_fields_table("Custom Environment", CustomEnvironmentSpec))
    return "".join(lines)


def generate_tui_runtime_reference() -> str:
    """Generate curated TUI settings/env reference from code-owned values."""
    from pydantic_core import PydanticUndefined

    from fast_agent.config import (
        LoggerSettings,
        ShellSettings,
        TerminalImageSettings,
        ToolDisplaySettings,
        TUISettings,
    )
    from fast_agent.constants import DOCUMENTED_ENV_VARS

    setting_sources = {
        "logger": LoggerSettings,
        "logger.terminal_images": TerminalImageSettings,
        "logger.tool_display": ToolDisplaySettings,
        "shell_execution": ShellSettings,
        "tui": TUISettings,
    }
    curated_settings = [
        "logger.streaming",
        "logger.enable_prompt_marks",
        "logger.progress_display",
        "logger.show_chat",
        "logger.show_tools",
        "logger.truncate_tools",
        "logger.theme_file",
        "logger.code_theme",
        "logger.render_fences_with_syntax",
        "logger.code_word_wrap",
        "logger.apply_patch_preview_max_lines",
        "logger.tool_display.layout",
        "logger.tool_display.arguments",
        "logger.tool_display.results",
        "logger.tool_display.show_successful_file_reads",
        "logger.tool_display.stream_edit_previews",
        "logger.tool_display.aggregate_parallel",
        "logger.terminal_images.enabled",
        "logger.terminal_images.backend",
        "logger.terminal_images.width",
        "logger.terminal_images.height",
        "shell_execution.tool_profile",
        "shell_execution.output_display_lines",
        "shell_execution.show_bash",
        "shell_execution.interactive_use_pty",
        "shell_execution.timeout_seconds",
        "shell_execution.warning_interval_seconds",
        "shell_execution.process_poll_max_wait_seconds",
        "shell_execution.foreground_auto_await_max_seconds",
        "shell_execution.managed_process_poll_history_folding",
        "tui.live_mode",
        "tui.detail",
    ]
    descriptions = {
        "logger.streaming": "Streaming renderer for assistant responses.",
        "logger.enable_prompt_marks": "Emit OSC 133 prompt marks for supported terminals.",
        "logger.progress_display": "Enable or disable progress display.",
        "logger.show_chat": "Show user and assistant messages on the console.",
        "logger.show_tools": "Show MCP server tool calls on the console.",
        "logger.truncate_tools": "Truncate long tool call display.",
        "logger.theme_file": "Optional Rich theme file for console styles.",
        "logger.code_theme": "Pygments/Rich syntax theme for Markdown code rendering.",
        "logger.render_fences_with_syntax": "Render Markdown code fences with Rich Syntax.",
        "logger.code_word_wrap": "Wrap Syntax-rendered code blocks instead of cropping.",
        "logger.apply_patch_preview_max_lines": (
            "Maximum lines to show in apply_patch and compact write_text_file previews."
        ),
        "logger.tool_display.layout": "Compact summary-first or full legacy tool rendering.",
        "logger.tool_display.arguments": (
            "Tool argument visibility; auto shows redacted six-row JSON previews and specialized "
            "bodies."
        ),
        "logger.tool_display.results": "Tool result body visibility.",
        "logger.tool_display.show_successful_file_reads": (
            "Show successful complete file-read activity in compact layout."
        ),
        "logger.tool_display.stream_edit_previews": (
            "Stream apply_patch/edit_file previews for the primary agent or all agents."
        ),
        "logger.tool_display.aggregate_parallel": (
            "Aggregate safe parallel generic calls when argument bodies are disabled."
        ),
        "logger.terminal_images.enabled": "Render image content in capable terminals.",
        "logger.terminal_images.backend": (
            "Auto uses reported terminal support, including Kitty in Herdr; "
            "use halfcell to opt out. Automatic Sixel rendering is fitted to the viewport."
        ),
        "logger.terminal_images.width": "Image render width.",
        "logger.terminal_images.height": "Image render height.",
        "shell_execution.tool_profile": "Direct-mode shell/process contract; canonical PTC uses shell/process.",
        "shell_execution.output_display_lines": "Maximum shell/read_text_file lines to display.",
        "shell_execution.show_bash": "Show shell command output on the console.",
        "shell_execution.interactive_use_pty": "Use a PTY for interactive prompt shell commands.",
        "shell_execution.timeout_seconds": "Maximum seconds without command output before termination.",
        "shell_execution.warning_interval_seconds": "Show timeout warnings every N seconds.",
        "shell_execution.process_poll_max_wait_seconds": "Maximum managed-process wait.",
        "shell_execution.foreground_auto_await_max_seconds": (
            "Maximum total foreground runtime before returning a live process."
        ),
        "shell_execution.managed_process_poll_history_folding": "Fold repetitive quiet managed-process polling.",
        "tui.live_mode": "Starting Live view for interactive sessions: alternate screen or native scrollback.",
    }

    lines: list[str] = []
    lines.append("<!--\n")
    lines.append("  GENERATED FILE — DO NOT EDIT.\n")
    lines.append("  Source: generate_reference_docs.py\n")
    lines.append("-->\n\n")
    lines.append("#### TUI environment variables\n\n")
    lines.append("| Symbol | Variable | Purpose |\n")
    lines.append("| --- | --- | --- |\n")
    for item in DOCUMENTED_ENV_VARS:
        if item.surface != "tui":
            continue
        lines.append(f"| `{item.symbol}` | `{item.value}` | {_escape_table(item.purpose)} |\n")

    lines.append("\n#### TUI-related settings\n\n")
    lines.append("| Setting | Environment variable | Type | Default | Description |\n")
    lines.append("| --- | --- | --- | --- | --- |\n")
    for setting_path in curated_settings:
        section, field_name = setting_path.rsplit(".", 1)
        model = setting_sources[section]
        field = model.model_fields[field_name]
        default = field.default
        if default is PydanticUndefined:
            default = field.get_default(call_default_factory=True) if field.default_factory else ""
        if isinstance(field.json_schema_extra, dict):
            default = field.json_schema_extra.get("default", default)
        description = descriptions.get(setting_path) or field.description or ""
        lines.append(
            f"| `{setting_path}` | `{_env_name(setting_path)}` | "
            f"`{_escape_table(_type_name(field.annotation))}` | {_default_text(default)} | "
            f"{_escape_table(description)} |\n"
        )

    return "".join(lines)


def _choose_alias(
    canonical: str,
    canonical_to_aliases: dict[str, list[str]],
) -> str | None:
    aliases = canonical_to_aliases.get(canonical, [])
    if not aliases:
        return None
    return sorted(aliases, key=lambda value: (len(value), value))[0]


def _normalize_provider_label(provider: str) -> str:
    return provider.strip().lower()


def _format_structured_output(provider: str, json_mode: str | None) -> str:
    if json_mode is None:
        if provider == "anthropic":
            return "`tool_use`"
        return "—"
    if json_mode == "schema":
        return "`json` (schema)"
    if json_mode == "object":
        return "`json` (object)"
    return f"`json` ({json_mode})"


def generate_models_reference() -> str:
    from fast_agent.core.exceptions import ModelConfigError
    from fast_agent.llm.model_database import GPT_63_ASTRA_MODEL, ModelDatabase
    from fast_agent.llm.model_factory import ModelFactory
    from fast_agent.llm.provider_types import Provider
    from fast_agent.llm.reasoning_effort import (
        ReasoningEffortSpec,
        available_reasoning_values,
    )
    from fast_agent.llm.text_verbosity import (
        TextVerbositySpec,
        available_text_verbosity_values,
    )

    canonical_to_aliases: dict[str, list[str]] = {}
    for alias, target in ModelFactory.MODEL_PRESETS.items():
        canonical = ModelDatabase.normalize_model_name(target)
        canonical_to_aliases.setdefault(canonical, []).append(alias)

    provider_overrides: dict[str, Provider] = {
        "moonshotai/kimi-k2": Provider.GROQ,
        "moonshotai/kimi-k2-instruct-0905": Provider.GROQ,
        "moonshotai/kimi-k2-thinking": Provider.GROQ,
        "moonshotai/kimi-k2-thinking-0905": Provider.GROQ,
        "qwen/qwen3-32b": Provider.GROQ,
    }

    def infer_provider(model_name: str, alias: str | None) -> Provider:
        overridden = provider_overrides.get(model_name)
        if overridden is not None:
            return overridden

        if alias:
            target = ModelFactory.MODEL_PRESETS.get(alias)
            if target:
                try:
                    return ModelFactory.parse_model_string(target).provider
                except ModelConfigError:
                    pass

        provider = ModelDatabase.get_default_provider(model_name)
        if provider is not None:
            return provider

        lower = model_name.lower()
        if lower.startswith(("gpt-5", "o1", "o3", "o4")):
            return Provider.RESPONSES
        if lower.startswith(("gpt-4", "gpt-4o")):
            return Provider.OPENAI
        if lower.startswith("claude-"):
            return Provider.ANTHROPIC
        if lower.startswith("gemini-"):
            return Provider.GOOGLE
        if lower.startswith("grok-"):
            return Provider.XAI
        if lower.startswith("qwen-"):
            return Provider.ALIYUN
        if lower.startswith("deepseek-"):
            return Provider.DEEPSEEK
        if "/" in lower:
            return Provider.HUGGINGFACE
        return Provider.GENERIC

    def model_base_name(
        model_name: str,
        alias: str | None,
        provider: Provider,
    ) -> str:
        if alias:
            return alias
        if ModelDatabase.get_default_provider(model_name) is not None:
            return model_name
        return f"{provider.config_name}.{model_name}"

    def format_reasoning(model_base: str, spec: ReasoningEffortSpec | None) -> str:
        if spec is None:
            return "—"

        values = available_reasoning_values(spec)
        values_text = ", ".join(f"`{value}`" for value in values) if values else "—"

        if spec.kind == "toggle":
            example_value = "off"
        elif spec.default is not None:
            example_value = str(spec.default.value)
        else:
            example_value = values[0] if values else "medium"

        example = f"{model_base}?reasoning={example_value}"

        return f"{spec.kind}: {values_text}<br>Example: `{example}`"

    def format_verbosity(model_base: str, spec: TextVerbositySpec | None) -> str:
        if spec is None:
            return "—"
        values = available_text_verbosity_values(spec)
        values_text = ", ".join(f"`{value}`" for value in values) if values else "—"
        example_value = values[0] if values else "medium"
        example = f"{model_base}?verbosity={example_value}"
        return f"{values_text}<br>Example: `{example}`"

    def format_tokenizes(tokenizes: list[str]) -> str:
        normalized = {mime.lower() for mime in tokenizes}
        labels: list[str] = []

        if any(mime.startswith("text/") for mime in normalized):
            labels.append("Text")
        if any(mime.startswith("image/") for mime in normalized):
            labels.append("Vision")
        if "application/pdf" in normalized:
            labels.append("Document")
        if any(mime.startswith("audio/") for mime in normalized):
            labels.append("Audio")
        if any(mime.startswith("video/") for mime in normalized):
            labels.append("Video")

        return ", ".join(labels) if labels else "—"

    def format_anthropic_web_tools(model_name: str) -> str:
        search_version = ModelDatabase.get_anthropic_web_search_version(model_name)
        fetch_version = ModelDatabase.get_anthropic_web_fetch_version(model_name)
        required_betas = ModelDatabase.get_anthropic_required_betas(model_name) or ()

        if not search_version and not fetch_version:
            return "—"

        details: list[str] = []
        if search_version:
            details.append(f"`web_search` ({search_version})")
        if fetch_version:
            details.append(f"`web_fetch` ({fetch_version})")
        if required_betas:
            joined = ", ".join(f"`{beta}`" for beta in required_betas)
            details.append(f"beta: {joined}")
        return "<br>".join(details)

    rows: list[tuple[str, str, str, str, str, str, str]] = []

    models = [
        (name, _choose_alias(name, canonical_to_aliases)) for name in ModelDatabase.list_models()
    ]
    # The shortest Astra alias uses Codex. Also show the public API route:
    # its default effort, billing and Persistent protocol are different.
    models.append((GPT_63_ASTRA_MODEL, "gpt63astra"))
    for model_name, alias in models:
        provider = infer_provider(model_name, alias)
        params = ModelDatabase.get_model_params(model_name, provider=provider)
        if params is None:
            continue
        provider_label = _normalize_provider_label(provider.config_name)
        model_label = model_base_name(model_name, alias, provider)

        tokenizes = format_tokenizes(params.tokenizes)
        structured = _format_structured_output(provider_label, params.json_mode)
        reasoning = format_reasoning(model_label, params.reasoning_effort_spec)
        verbosity = format_verbosity(model_label, params.text_verbosity_spec)
        web_tools = format_anthropic_web_tools(model_name)

        if structured == "—" and reasoning == "—" and verbosity == "—" and web_tools == "—":
            continue

        rows.append(
            (
                f"`{model_label}`",
                f"`{provider_label}`",
                tokenizes,
                structured,
                reasoning,
                verbosity,
                web_tools,
            )
        )

    rows.sort(key=lambda row: (row[1], row[0]))

    lines: list[str] = []
    lines.append("<!--\n")
    lines.append("  GENERATED FILE — DO NOT EDIT.\n")
    lines.append("  Source: generate_reference_docs.py\n")
    lines.append("-->\n\n")
    lines.append(
        "| Model | Provider | Tokenizes | Structured Output | Reasoning | Verbosity | Built-in Web Tools |\n"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- |\n")

    for model, provider, tokenizes, structured, reasoning, verbosity, web_tools in rows:
        lines.append(
            f"| {model} | {provider} | {tokenizes} | {structured} | {reasoning} | {verbosity} | {web_tools} |\n"
        )

    return "".join(lines)


def _format_alias_table(
    entries: list[tuple[str, str]], *, two_column: bool, marked_entries: set[str] | None = None
) -> str:
    """Format alias table with optional markers for specific entries.

    Args:
        entries: List of (alias, target) tuples
        two_column: Use 2-column layout if True, else 4-column
        marked_entries: Set of alias names to mark with (*) suffix
    """
    marked = marked_entries or set()

    def fmt_cell(s: str, is_alias: bool = False) -> str:
        if not s:
            return ""
        # Add (*) marker for aliases that need it
        if is_alias and s in marked:
            return f"`{s}` \\*"
        return f"`{s}`"

    entries = sorted(entries, key=lambda t: t[0].lower())

    if not entries:
        return "_No aliases defined._\n"

    if two_column:
        lines: list[str] = []
        lines.append("| Model Alias | Maps to |\n")
        lines.append("| --- | --- |\n")
        for alias, target in entries:
            lines.append(f"| {fmt_cell(alias, is_alias=True)} | {fmt_cell(target)} |\n")
        return "".join(lines)

    # 4-column layout (two alias columns side-by-side)
    half = (len(entries) + 1) // 2
    left = entries[:half]
    right = entries[half:]

    lines = []
    lines.append("| Model Alias | Maps to | Model Alias | Maps to |\n")
    lines.append("| --- | --- | --- | --- |\n")
    for i in range(half):
        a1, t1 = left[i]
        if i < len(right):
            a2, t2 = right[i]
        else:
            a2, t2 = "", ""
        lines.append(
            f"| {fmt_cell(a1, is_alias=True)} | {fmt_cell(t1)} | {fmt_cell(a2, is_alias=True)} | {fmt_cell(t2)} |\n"
        )
    return "".join(lines)


def _provider_name_map(repo_root: Path) -> dict[str, str]:
    """
    Map Provider enum member name -> provider config string (e.g. OPENAI -> "openai").
    """
    provider_types = repo_root / "src" / "fast_agent" / "llm" / "provider_types.py"
    tree = ast.parse(provider_types.read_text(encoding="utf-8"))

    mapping: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Provider":
            for stmt in node.body:
                if (
                    isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name)
                ):
                    key = stmt.targets[0].id
                    # Provider members are assigned tuples like ("openai", "OpenAI")
                    if isinstance(stmt.value, ast.Tuple) and stmt.value.elts:
                        first = stmt.value.elts[0]
                        if isinstance(first, ast.Constant) and isinstance(first.value, str):
                            mapping[key] = first.value
    return mapping


def _load_model_factory_constants(
    repo_root: Path,
) -> tuple[dict[str, str], dict[str, str], set[str], set[str]]:
    """
    Load model presets/default providers, preferring runtime metadata when available.
    Returns (model_aliases, default_providers, effort_suffixes).
    """
    try:
        if str(repo_root / "src") not in sys.path:
            sys.path.insert(0, str(repo_root / "src"))
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))

        from fast_agent.llm.model_aliases import BUILTIN_MODEL_ALIASES
        from fast_agent.llm.model_database import ModelDatabase
        from fast_agent.llm.provider_types import Provider

        provider_names = {provider.value for provider in Provider}
        model_aliases = dict(BUILTIN_MODEL_ALIASES)
        default_providers = {
            model_name: provider.value
            for model_name in ModelDatabase.MODELS
            if (provider := ModelDatabase.get_default_provider(model_name)) is not None
        }
        return model_aliases, default_providers, set(), provider_names
    except Exception:
        pass

    model_aliases_module = repo_root / "src" / "fast_agent" / "llm" / "model_aliases.py"
    tree = ast.parse(model_aliases_module.read_text(encoding="utf-8"))

    provider_map = _provider_name_map(repo_root)
    provider_names: set[str] = set(provider_map.values())

    model_aliases: dict[str, str] = {}
    default_providers: dict[str, str] = {}
    effort_suffixes: set[str] = set()

    for node in tree.body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "BUILTIN_MODEL_ALIASES"
            and node.value is not None
        ):
            model_aliases = ast.literal_eval(node.value)

    return model_aliases, default_providers, effort_suffixes, provider_names


def _infer_provider_for_model_string(
    model_string: str,
    *,
    default_providers: dict[str, str],
    provider_names: set[str],
    effort_suffixes: set[str],
) -> str | None:
    """
    Infer provider from a model string using the same high-level rules as ModelFactory.parse_model_string.
    """
    base = model_string.rsplit(":", 1)[0]
    parts = base.split(".")

    # Strip reasoning suffix if present
    if len(parts) > 1 and parts[-1].lower() in effort_suffixes:
        base = ".".join(parts[:-1])
        parts = base.split(".")

    if parts and parts[0] in provider_names:
        return parts[0]

    return default_providers.get(base)


def _include_default_model_name(provider_name: str, model_name: str) -> bool:
    """
    Heuristic for which "default provider" model names to show in provider docs.

    Goal: keep tables readable by excluding heavily versioned names.
    """
    # Exclude date/version stamped releases in the alias tables
    if "-20" in model_name:
        return False
    # Exclude long Bedrock ids etc (not shown via this table)
    if provider_name == "bedrock":
        return False
    return True


def generate_model_alias_table(
    provider_name: str,
    *,
    include_default_models: bool,
    two_column: bool = True,
    repo_root: Path,
) -> str:
    """
    Generate a provider-specific model alias table from fast-agent source-of-truth.

    Includes:
      - "default provider" model names from ModelDatabase (e.g. `gpt-5` defaults to OpenAI)
      - short aliases from ModelFactory.MODEL_PRESETS (e.g. `sonnet` -> `claude-sonnet-4-6`)
    """
    model_aliases, default_providers, effort_suffixes, provider_names = (
        _load_model_factory_constants(repo_root)
    )

    entries: dict[str, str] = {}

    if include_default_models:
        for model_name, default_provider in default_providers.items():
            if default_provider == provider_name and _include_default_model_name(
                provider_name, model_name
            ):
                entries[model_name] = model_name

    for alias, target in model_aliases.items():
        inferred = _infer_provider_for_model_string(
            target,
            default_providers=default_providers,
            provider_names=provider_names,
            effort_suffixes=effort_suffixes,
        )
        if inferred == provider_name:
            entries[alias] = target

    return _format_alias_table(list(entries.items()), two_column=two_column)


def generate_current_model_table(provider_name: str) -> str:
    from fast_agent.llm.model_selection import ModelSelectionCatalog
    from fast_agent.llm.provider_types import Provider

    providers = {provider.config_name: provider for provider in Provider}
    provider = providers[provider_name]

    lines = [
        "| Model string or alias | Resolves to / equivalent | Notes |\n",
        "| --- | --- | --- |\n",
    ]

    for entry in ModelSelectionCatalog.list_current_entries(provider):
        notes: list[str] = []
        if entry.fast:
            notes.append("Fast")
        if entry.description:
            notes.append(entry.description)
        note = ", ".join(notes) if notes else "—"
        lines.append(f"| `{entry.alias}` | `{entry.model}` | {note} |\n")

    return "".join(lines)


def main() -> int:
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    repo_root = _find_fast_agent_repo()

    # Docs generation process note:
    # - See docs/docs/ref/generated_docs.md for contributor-facing instructions.
    # - Typical invocation from the fast-agent repo root:
    #     uv run python docs/generate_reference_docs.py
    # - FAST_AGENT_REPO_PATH is available for unusual local checkouts.

    # Alias tables are generated from source (AST) so they work even when fast_agent runtime deps
    # aren't installed in the docs environment.
    # include_default_models=True includes models that have a default provider (no prefix needed)
    _write(
        GENERATED_DIR / "model_aliases_anthropic.md",
        generate_model_alias_table(
            "anthropic",
            include_default_models=True,
            two_column=False,
            repo_root=repo_root,
        ),
    )
    _write(
        GENERATED_DIR / "model_aliases_responses.md",
        generate_model_alias_table(
            "responses",
            include_default_models=True,
            two_column=True,
            repo_root=repo_root,
        ),
    )
    # Keep Codex OAuth aliases in a dedicated include so provider docs can embed
    # a focused table (`codexplan`, `codexplan54`, etc.) instead of relying only
    # on the mixed OpenAI/Responses table.
    _write(
        GENERATED_DIR / "model_aliases_codexresponses.md",
        generate_model_alias_table(
            "codexresponses",
            include_default_models=True,
            two_column=True,
            repo_root=repo_root,
        ),
    )
    _write(
        GENERATED_DIR / "model_aliases_hf.md",
        generate_model_alias_table(
            "hf",
            include_default_models=True,
            two_column=True,
            repo_root=repo_root,
        ),
    )
    _write(
        GENERATED_DIR / "model_aliases_groq.md",
        generate_model_alias_table(
            "groq",
            include_default_models=True,
            two_column=True,
            repo_root=repo_root,
        ),
    )
    _write(
        GENERATED_DIR / "model_aliases_deepseek.md",
        generate_model_alias_table(
            "deepseek",
            include_default_models=True,
            two_column=True,
            repo_root=repo_root,
        ),
    )
    _write(
        GENERATED_DIR / "model_aliases_google.md",
        generate_model_alias_table(
            "google",
            include_default_models=True,
            two_column=False,
            repo_root=repo_root,
        ),
    )
    _write(
        GENERATED_DIR / "model_aliases_xai.md",
        generate_model_alias_table(
            "xai",
            include_default_models=True,
            two_column=False,
            repo_root=repo_root,
        ),
    )
    _write(
        GENERATED_DIR / "model_aliases_aliyun.md",
        generate_model_alias_table(
            "aliyun",
            include_default_models=True,
            two_column=True,
            repo_root=repo_root,
        ),
    )
    _write(
        GENERATED_DIR / "model_aliases_metaai.md",
        generate_model_alias_table(
            "metaai",
            include_default_models=True,
            two_column=True,
            repo_root=repo_root,
        ),
    )

    # Best-effort: these require importing `fast_agent` (and its runtime deps).
    _try_enable_fast_agent_import(repo_root)
    skip_workflows = os.getenv("FAST_AGENT_DOCS_SKIP_WORKFLOWS", "").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    try:
        if not skip_workflows:
            _write(GENERATED_DIR / "workflows_reference.md", generate_workflows_reference())
        _write(
            GENERATED_DIR / "fastagent_harness_method.md",
            generate_fastagent_harness_method_reference(),
        )
        _write(GENERATED_DIR / "harness_reference.md", generate_harness_reference())
        _write(GENERATED_DIR / "extension_reference.md", generate_extension_reference())
        _write(GENERATED_DIR / "request_params_reference.md", generate_request_params_reference())
        _write(
            GENERATED_DIR / "streaming_timeout_defaults.md", generate_streaming_timeout_defaults()
        )
        _write(GENERATED_DIR / "models_reference.md", generate_models_reference())
        _write(
            GENERATED_DIR / "current_models_responses.md", generate_current_model_table("responses")
        )
        _write(
            GENERATED_DIR / "current_models_codexresponses.md",
            generate_current_model_table("codexresponses"),
        )
        _write(GENERATED_DIR / "current_models_openai.md", generate_current_model_table("openai"))
        _write(GENERATED_DIR / "current_models_metaai.md", generate_current_model_table("metaai"))
        _write(GENERATED_DIR / "tui_runtime_reference.md", generate_tui_runtime_reference())
        _write(GENERATED_DIR / "compaction_config_snippet.md", generate_compaction_config_snippet())
        _write(GENERATED_DIR / "cache_warm_config_snippet.md", generate_cache_warm_config_snippet())
        _write(
            GENERATED_DIR / "cache_warm_settings_reference.md",
            generate_cache_warm_settings_reference(),
        )
        _write(GENERATED_DIR / "copilot_config_snippet.md", generate_copilot_config_snippet())
        _write(GENERATED_DIR / "ptc_config_snippet.md", generate_ptc_config_snippet())
        _write(
            GENERATED_DIR / "session_history_config_snippet.md",
            generate_session_history_config_snippet(),
        )
        _write(GENERATED_DIR / "ptc_model_defaults.md", generate_ptc_model_defaults_snippet())
        _write(
            GENERATED_DIR / "compaction_settings_reference.md",
            generate_compaction_settings_reference(),
        )
        execution_environments_resource = generate_execution_environments_internal_resource()
        _write(
            GENERATED_DIR / "execution_environments_reference.md",
            execution_environments_resource,
        )
        _write(
            SHARED_RESOURCES_DIR / "execution_environments.md",
            execution_environments_resource,
        )
        (GENERATED_DIR / "_generation_warnings.md").unlink(missing_ok=True)
    except Exception as exc:
        _write(
            GENERATED_DIR / "_generation_warnings.md",
            f"Generated alias tables successfully, but skipped import-based references: `{type(exc).__name__}: {exc}`\n",
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
