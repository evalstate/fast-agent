#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT

# Keep build outputs and the install outside the checkout.
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1

cd "$REPO_ROOT"
uv build --out-dir "$WORK_DIR/dist"
uv build --package fast-agent-acp --out-dir "$WORK_DIR/dist"
wheels=("$WORK_DIR"/dist/fast_agent_mcp-*.whl)
if [[ ${#wheels[@]} -ne 1 || ! -f "${wheels[0]}" ]]; then
    echo "Expected exactly one fast-agent-mcp wheel in $WORK_DIR/dist" >&2
    exit 1
fi

TEST_DIR="$WORK_DIR/test_install"
mkdir -p "$TEST_DIR"
uv venv "$TEST_DIR/.venv"
FAST_AGENT_BIN="$TEST_DIR/.venv/bin/fast-agent"
FAST_AGENT_PYTHON="$TEST_DIR/.venv/bin/python"

cd "$TEST_DIR"
uv pip install --python "$FAST_AGENT_PYTHON" "${wheels[0]}"

# The default wheel needs neither plugin-supplied dialogs nor the tracing SDK.
"$FAST_AGENT_PYTHON" -I - <<'PY'
import sys
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from sysconfig import get_path

print(f"Wheel venv: Python {sys.version.split()[0]} ({sys.executable})")
if find_spec("prompt_toolkit") is not None:
    raise SystemExit("The wheel unexpectedly installed prompt-toolkit")
if find_spec("opentelemetry.sdk") is not None:
    raise SystemExit("The default wheel unexpectedly installed the OpenTelemetry SDK")
site_packages = Path(get_path("purelib")).resolve()
for name in (
    "fast_agent.cli.__main__",
    "fast_agent.config",
    "fast_agent.ui.live.standalone",
    "fast_agent.ui.elicitation_form",
    "fast_agent.ui.model_picker",
    "fast_agent.ui.llamacpp_model_picker",
):
    module_path = Path(import_module(name).__file__).resolve()
    if not module_path.is_relative_to(site_packages):
        raise SystemExit(f"Expected {name} in {site_packages}, found {module_path}")
    print(f"✅ Installed wheel import: {module_path}")
PY

# Run the quickstart command
"$FAST_AGENT_BIN" quickstart workflow

# Check if workflows folder was created AND contains files
if [ -d "workflow" ] && [ -f "workflow/chaining.py" ] && [ -f "workflow/fast-agent.yaml" ]; then
    echo "✅ Test successful: workflow examples created!"
else
    echo "❌ Test failed: workflow examples not created."
    echo "Contents of workflow directory:"
    ls -la workflow/ 2>/dev/null || echo "Directory doesn't exist"
    exit 1
fi

# Test the setup command (non-interactive; accept defaults)
printf '\n' | "$FAST_AGENT_BIN" scaffold --force

# Check that setup created the expected files in the current directory
if [ -f "fast-agent.yaml" ] && [ -f "fast-agent.secrets.yaml" ] && [ -f "agent.py" ]; then
    echo "✅ Test successful: setup created config, secrets, and agent.py!"
else
    echo "❌ Test failed: setup did not create expected files."
    echo "Directory contents:"
    ls -la
    exit 1
fi

# Smoke test: import the generated agent module
echo "Running smoke import test for generated agent.py..."
"$FAST_AGENT_PYTHON" - <<'PY'
try:
    import agent  # noqa: F401
    print("✅ Smoke import successful: agent module imports")
except Exception as e:
    print("❌ Smoke import failed:", e)
    raise
PY

# Smoke test: cards CLI with home-scoped registry configuration and override
echo "Running cards CLI home smoke test..."
FAST_AGENT_BIN="$FAST_AGENT_BIN" bash "$REPO_ROOT/scripts/test_cards_cli_env.sh"

# Smoke test: plugins CLI with env/global config merging and local marketplace
echo "Running plugins CLI env smoke test..."
FAST_AGENT_BIN="$FAST_AGENT_BIN" FAST_AGENT_PYTHON="$FAST_AGENT_PYTHON" \
    bash "$REPO_ROOT/scripts/test_plugins_cli_env.sh"

# The main wheel also installs fast-agent-acp. Install the wrapper last and
# exercise its own launcher against the local build, before release pinning.
uv pip install --python "$FAST_AGENT_PYTHON" --no-deps "$WORK_DIR"/dist/fast_agent_acp-*.whl
"$TEST_DIR/.venv/bin/fast-agent-acp" --help > /dev/null

echo "Test completed successfully!"
