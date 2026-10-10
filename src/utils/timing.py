"""Monotonic timing helper."""

from __future__ import annotations

from contextlib import contextmanager
from time import perf_counter
from typing import Iterator


@contextmanager
def elapsed_milliseconds(result: dict[str, float]) -> Iterator[None]:
    """Record elapsed milliseconds under ``result['runtime_ms']``."""

    started = perf_counter()
    try:
        yield
    finally:
        result["runtime_ms"] = (perf_counter() - started) * 1000.0

