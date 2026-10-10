"""Character and word error-rate calculations."""

from __future__ import annotations

from dataclasses import dataclass

from src.evaluation.edit_distance import levenshtein_distance


@dataclass(frozen=True, slots=True)
class ErrorRateResult:
    """An error rate plus the counts needed to audit it."""

    value: float | None
    edit_distance: int
    reference_length: int
    status: str


def _error_rate(reference: list[str], hypothesis: list[str]) -> ErrorRateResult:
    distance = levenshtein_distance(reference, hypothesis)
    reference_length = len(reference)
    if reference_length == 0:
        return ErrorRateResult(
            value=None,
            edit_distance=distance,
            reference_length=0,
            status="undefined_empty_reference",
        )
    return ErrorRateResult(
        value=distance / reference_length,
        edit_distance=distance,
        reference_length=reference_length,
        status="defined",
    )


def character_error_rate(reference: str, hypothesis: str) -> ErrorRateResult:
    """Calculate CER from text that has already been normalized."""

    return _error_rate(list(reference), list(hypothesis))


def word_error_rate(reference: str, hypothesis: str) -> ErrorRateResult:
    """Calculate WER using whitespace-delimited tokens."""

    return _error_rate(reference.split(), hypothesis.split())

