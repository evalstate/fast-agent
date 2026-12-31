import os
from collections.abc import Callable, Generator
from contextlib import contextmanager, suppress
from typing import Protocol

from fast_agent.utils.text import strip_to_none


class HuggingFaceHubIdentity(Protocol):
    def whoami(self, token: bool | str | None = None, *, cache: bool = False) -> object: ...


def get_huggingface_profile() -> str | None:
    """The named OAuth profile selected for this process, not the default login."""
    return os.environ.get("HF_PROFILE") or None


@contextmanager
def use_huggingface_profile(name: str) -> Generator[None, None, None]:
    """Select a stored Hub OAuth profile for one CLI invocation, including child processes."""
    # Hub reads HF_PROFILE at import time. Use the same validating selector as
    # `hf --profile` so previously imported Hub clients see the change too.
    from huggingface_hub.utils import _auth

    previous_profile = _auth._PROFILE
    previous_env = os.environ.get("HF_PROFILE")
    _auth._set_profile(name)
    try:
        os.environ["HF_PROFILE"] = name
        yield
    finally:
        _auth._PROFILE = previous_profile
        if previous_env is None:
            os.environ.pop("HF_PROFILE", None)
        else:
            os.environ["HF_PROFILE"] = previous_env


def get_huggingface_hub_token(
    token_provider: Callable[[], object] | None = None,
) -> str | None:
    """Resolve implicit credentials via Hub, including profile selection and OAuth refresh."""
    if token_provider is None:
        from huggingface_hub import get_token

        token_provider = get_token
    with suppress(Exception):
        token = token_provider()
        return strip_to_none(token) if isinstance(token, str) else None
    return None


def is_huggingface_hub_logged_in(api: HuggingFaceHubIdentity | None = None) -> bool:
    """Return True when the Hugging Face Hub library can verify an active login."""
    with suppress(Exception):
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi()
        api.whoami(cache=True)
        return True
    return False
