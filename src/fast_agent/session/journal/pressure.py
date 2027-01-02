"""Advisory storage observations; only the filesystem can reject a write."""

from __future__ import annotations

import errno
import logging
import shutil
import time
from typing import TYPE_CHECKING

from fast_agent.tools.process_resources import (
    ProcessResourceObservationState,
    ProcessResourceSnapshot,
    observe_disk_resources,
)

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)

RECOVERY_HINT = "Free disk space or quota on the journal filesystem before retrying."
_PRESSURE_ERRNOS = {errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)}


def is_disk_pressure(error: BaseException) -> bool:
    current: BaseException | None = error
    while current is not None:
        if isinstance(current, OSError) and current.errno in _PRESSURE_ERRNOS:
            return True
        current = current.__cause__
    return False


class DiskWarning:
    def __init__(self) -> None:
        self._next_check = 0.0
        self._state = ProcessResourceObservationState()

    def observe(self, path: Path) -> None:
        now = time.monotonic()
        if now < self._next_check:
            return
        self._next_check = now + 60.0
        try:
            disk = shutil.disk_usage(path)
        except OSError:
            return
        sample = ProcessResourceSnapshot(
            sampled_at=now, disk_total_bytes=disk.total, disk_free_bytes=disk.free
        )
        previous = self._state.previous or sample
        self._state.previous = sample
        if warning := observe_disk_resources(self._state, sample, previous):
            logger.warning("Journal storage at %s: %s", path, warning)
