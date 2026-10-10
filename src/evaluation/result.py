"""Serializable evaluation records with explicit undefined metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from src.evaluation.metrics import ErrorRateResult
from src.evaluation.recovery import RecoveryResult


@dataclass(frozen=True, slots=True)
class TextEvaluationResult:
    document_id: str
    configuration: str
    reference_text: str
    predicted_text: str
    cer: ErrorRateResult
    wer: ErrorRateResult
    recovery: RecoveryResult | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.document_id.strip():
            raise ValueError("document_id must not be empty")
        if not self.configuration.strip():
            raise ValueError("configuration must not be empty")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible dictionary."""

        return asdict(self)

