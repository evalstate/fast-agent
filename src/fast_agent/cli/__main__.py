import os
import sys

from fast_agent.cli.asyncio_utils import set_asyncio_exception_handler
from fast_agent.cli.main import app
from fast_agent.constants import FAST_AGENT_SHELL_CHILD_ENV
from fast_agent.utils.async_utils import configure_uvloop, ensure_event_loop


def main() -> None:
    """Capture the unmodified invocation and run the same Typer app as embedded callers."""
    from fast_agent.cli.runtime.program_resume import capture_cli_invocation
    from fast_agent.integrations.program_resume import capture_program_resume_token

    capture_program_resume_token()
    capture_cli_invocation(sys.argv)
    if os.getenv(FAST_AGENT_SHELL_CHILD_ENV):
        print(
            "fast-agent is already running inside a fast-agent shell command. "
            "Exit the shell or unset FAST_AGENT_SHELL_CHILD to continue.",
            file=sys.stderr,
        )
        sys.exit(1)
    requested_uvloop, enabled_uvloop = configure_uvloop()
    if requested_uvloop and not enabled_uvloop:
        print(
            "FAST_AGENT_UVLOOP is set but uvloop is unavailable; falling back to asyncio.",
            file=sys.stderr,
        )
    try:
        loop = ensure_event_loop()

        set_asyncio_exception_handler(loop)
    except RuntimeError:
        # No running loop yet (rare for sync entry), safe to ignore
        pass

    try:
        app()
    except KeyboardInterrupt:
        raise SystemExit(130) from None


def standalone_main() -> None:
    """Process entry point; embedded callers of main() never opt into GC changes."""
    policy = os.getenv("FAST_AGENT_SHUTDOWN", "auto")
    if sys.implementation.name == "cpython" and policy in ("auto", "fast"):
        from fast_agent.cli.fast_exit import run_standalone

        run_standalone(main, policy)
    else:
        main()


if __name__ == "__main__":
    standalone_main()
