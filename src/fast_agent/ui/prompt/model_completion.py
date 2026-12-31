"""Model references insert ordinary, provider-qualified text, never a model switch."""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from fast_agent.config import Settings
    from fast_agent.ui.model_mentions import ModelMention


@dataclass(frozen=True, slots=True)
class ModelReference:
    start: int
    query: str
    delegate: bool = False

    def replacement(self, spec: str) -> str:
        if self.delegate:
            return f"Delegate to Herdr workers using {spec}: "
        return spec + " "


_REFERENCE = re.compile(r"(?<!\S)\^(m|model|delegate):([\w.-]*)\Z", re.IGNORECASE)
_AFTER_MODEL = re.compile(r"(?<!\S)model[ \t]+([\w.-]*)\Z", re.IGNORECASE)


def model_reference(before: str, *, requested: bool) -> ModelReference | None:
    """Only take over ordinary prose after 'model ' on an explicit completion request."""
    if before.lstrip().startswith(("/", "!")):
        return None
    line = before.rsplit("\n", 1)[-1]
    offset = len(before) - len(line)
    if "^" in line and (match := _REFERENCE.search(line)):
        return ModelReference(offset + match.start(), match[2], match[1].lower() == "delegate")
    if requested and (match := _AFTER_MODEL.search(line)):
        return ModelReference(offset + match.start(1), match[1])
    return None


class ModelCompletionIndex:
    """Session-local ready routes shared by the inline menu and insert sheet."""

    def __init__(
        self,
        settings: Settings | None,
        recent_models: Callable[[], Sequence[str]],
    ) -> None:
        self._settings = settings
        self._recent_models = recent_models
        self._inserted: list[str] = []
        self._loaded_recents: tuple[str, ...] = ()
        self._expires = 0.0
        self._lock = asyncio.Lock()
        self.rows: tuple[ModelMention, ...] = ()
        self.error: str | None = None

    def needs_refresh(self) -> bool:
        return (
            time.monotonic() >= self._expires
            or tuple(self._recent_models()) != self._loaded_recents
        )

    def _load(self, recent: tuple[str, ...]) -> tuple[ModelMention, ...]:
        from fast_agent.config import get_settings
        from fast_agent.ui.model_mentions import load_model_mentions

        return load_model_mentions(self._settings or get_settings(), recent)

    async def load(self) -> tuple[ModelMention, ...]:
        async with self._lock:
            if self.needs_refresh():
                recent = tuple(self._recent_models())
                try:
                    self.rows = await asyncio.to_thread(self._load, (*self._inserted, *recent))
                except Exception:
                    # Credential checks can fail; never show exception text containing secrets.
                    self.error = "Could not check model credentials"
                    self.rows = ()
                else:
                    self.error = None
                self._loaded_recents = recent
                self._expires = time.monotonic() + 60
            return self.rows

    @property
    def recent_inserts(self) -> tuple[str, ...]:
        return tuple(self._inserted)

    def record(self, spec: str) -> None:
        """Prioritise recent inserts without touching the chat model's switch history."""
        self._inserted = [spec, *(s for s in self._inserted if s != spec)][:12]
        for row in self.rows:
            if row.spec == spec:
                self.rows = (replace(row, recent=True), *(r for r in self.rows if r.spec != spec))
                break
        else:
            # The picker can introduce a route that wasn't in the inline catalogue.
            self._expires = 0.0
