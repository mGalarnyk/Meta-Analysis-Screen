"""Bounded retries for transient local/cloud-backed filesystem failures."""
from __future__ import annotations

import errno
import time
from typing import Callable, TypeVar


T = TypeVar("T")
TRANSIENT_IO_ERRNOS = {errno.EAGAIN, errno.EBUSY, errno.ETIMEDOUT}


def is_transient_io_error(exc: BaseException) -> bool:
    return isinstance(exc, TimeoutError) or (
        isinstance(exc, OSError) and exc.errno in TRANSIENT_IO_ERRNOS
    )


def retry_transient_io(
    operation: Callable[[], T],
    *,
    description: str,
    attempts: int = 5,
    base_delay_seconds: float = 2.0,
) -> T:
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except OSError as exc:
            if not is_transient_io_error(exc) or attempt == attempts:
                raise
            delay = base_delay_seconds * attempt
            print(
                f"[io-retry] {description}: {type(exc).__name__}: {exc}; "
                f"retrying in {delay:.1f}s ({attempt}/{attempts})",
                flush=True,
            )
            time.sleep(delay)
    raise AssertionError("unreachable")
