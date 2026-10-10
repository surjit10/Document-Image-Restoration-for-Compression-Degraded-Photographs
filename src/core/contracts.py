"""Shared data contracts used by every restoration stage."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np

from src.core.validation import validate_image_array


class StageStatus(StrEnum):
    SUCCESS = "success"
    FALLBACK = "fallback"
    SKIPPED = "skipped"
    FAILED = "failed"


class StageMethod(StrEnum):
    CLASSICAL = "classical"
    LEARNED = "learned"
    NONE = "none"


@dataclass(slots=True)
class PipelineContext:
    """Metadata passed between stages without hidden global state."""

    document_id: str
    source_path: Path | None = None
    transmission_metadata: dict[str, Any] = field(default_factory=dict)
    transforms: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.document_id.strip():
            raise ValueError("document_id must not be empty")


@dataclass(slots=True)
class StageResult:
    """Observable result returned by a restoration stage."""

    image: np.ndarray | None
    status: StageStatus
    method: StageMethod
    parameters: dict[str, Any] = field(default_factory=dict)
    runtime_ms: float = 0.0
    warnings: list[str] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    diagnostic_images: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.runtime_ms < 0:
            raise ValueError("runtime_ms must be non-negative")
        if self.status in {StageStatus.SUCCESS, StageStatus.FALLBACK} and self.image is None:
            raise ValueError(f"{self.status.value} result must contain an image")
        if self.image is not None:
            validate_image_array(self.image)
        for name, diagnostic_image in self.diagnostic_images.items():
            if not name.strip():
                raise ValueError("diagnostic image names must not be empty")
            validate_image_array(diagnostic_image)

