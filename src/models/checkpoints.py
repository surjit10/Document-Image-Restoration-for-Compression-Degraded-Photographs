"""Checkpoint integrity helpers shared by learned model adapters."""

from __future__ import annotations

import hashlib
from pathlib import Path


class ModelLoadError(RuntimeError):
    """Raised when a learned model cannot be loaded exactly as configured."""


def verify_sha256(path: Path, expected: str) -> None:
    if not path.is_file():
        raise ModelLoadError(f"checkpoint does not exist: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected:
        raise ModelLoadError(
            f"checkpoint SHA-256 mismatch for {path}: expected {expected}, got {actual}"
        )
