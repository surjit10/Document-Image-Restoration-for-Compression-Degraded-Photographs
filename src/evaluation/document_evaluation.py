"""Per-document OCR scoring against the original and baseline references."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import subprocess
from typing import Any

import numpy as np

from src.evaluation.metrics import ErrorRateResult, character_error_rate, word_error_rate
from src.evaluation.ocr import CommandRunner, TesseractConfig, run_tesseract
from src.evaluation.recovery import RecoveryResult, recovery_fraction
from src.evaluation.result import TextEvaluationResult
from src.evaluation.text_normalization import TextNormalizationPolicy, normalize_text


ORIGINAL_REFERENCE = "original_reference"
TRANSMISSION_BASELINE = "transmission_baseline"


def evaluate_text(
    document_id: str,
    configuration: str,
    reference_text: str,
    predicted_text: str,
    policy: TextNormalizationPolicy,
    *,
    metadata: dict[str, Any] | None = None,
) -> TextEvaluationResult:
    """Normalize both texts with one policy, then score CER and WER."""

    reference = normalize_text(reference_text, policy)
    predicted = normalize_text(predicted_text, policy)
    return TextEvaluationResult(
        document_id=document_id,
        configuration=configuration,
        reference_text=reference,
        predicted_text=predicted,
        cer=character_error_rate(reference, predicted),
        wer=word_error_rate(reference, predicted),
        metadata=dict(metadata or {}),
    )


def evaluate_image(
    document_id: str,
    configuration: str,
    image: np.ndarray,
    reference_text: str,
    ocr_config: TesseractConfig,
    policy: TextNormalizationPolicy,
    *,
    runner: CommandRunner = subprocess.run,
) -> TextEvaluationResult:
    """Recognize one image with the fixed OCR settings and score it."""

    ocr = run_tesseract(image, ocr_config, runner=runner)
    return evaluate_text(
        document_id,
        configuration,
        reference_text,
        ocr.text,
        policy,
        metadata={
            "ocr_runtime_ms": ocr.runtime_ms,
            "ocr_command": list(ocr.command),
            "raw_predicted_text": ocr.text,
        },
    )


@dataclass(frozen=True, slots=True)
class ReferenceComparison:
    """CER change of one result relative to the per-document references.

    ``absolute_cer_change`` is ``result - baseline``, so negative is better.
    ``relative_cer_reduction`` is ``(baseline - result) / baseline``.
    """

    absolute_cer_change: float | None
    relative_cer_reduction: float | None
    relative_status: str
    recovery: RecoveryResult

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compare_to_references(
    original_reference: ErrorRateResult,
    baseline: ErrorRateResult,
    result: ErrorRateResult,
) -> ReferenceComparison:
    """Report recovery, absolute change, and relative reduction with reasons."""

    values = (original_reference.value, baseline.value, result.value)
    if any(value is None for value in values):
        return ReferenceComparison(
            absolute_cer_change=None,
            relative_cer_reduction=None,
            relative_status="undefined_error_rate",
            recovery=RecoveryResult(value=None, status="undefined_error_rate"),
        )
    original_value, baseline_value, result_value = values
    assert original_value is not None and baseline_value is not None and result_value is not None

    if baseline_value == 0:
        relative = None
        relative_status = "undefined_zero_baseline"
    else:
        relative = (baseline_value - result_value) / baseline_value
        relative_status = "defined"
    return ReferenceComparison(
        absolute_cer_change=result_value - baseline_value,
        relative_cer_reduction=relative,
        relative_status=relative_status,
        recovery=recovery_fraction(
            ceiling_error=original_value,
            baseline_error=baseline_value,
            result_error=result_value,
        ),
    )
