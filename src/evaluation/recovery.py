"""Recovery fraction for lower-is-better error metrics."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True, slots=True)
class RecoveryResult:
    value: float | None
    status: str


def recovery_fraction(
    *,
    ceiling_error: float,
    baseline_error: float,
    result_error: float,
    zero_tolerance: float = 1e-12,
) -> RecoveryResult:
    """Return the fraction of the baseline-to-ceiling error gap recovered.

    The calculation is ``(baseline - result) / (baseline - ceiling)``. Values
    below zero and above one are retained because they are meaningful observed
    outcomes. A zero denominator is returned as an explicit undefined result.
    A negative denominator, where the transmitted baseline is better than the
    original reference, has no standard recovery interpretation and is also
    returned as undefined with its own reason.
    """

    values = (ceiling_error, baseline_error, result_error)
    if not all(math.isfinite(value) and value >= 0 for value in values):
        raise ValueError("error rates must be finite non-negative numbers")
    if zero_tolerance < 0:
        raise ValueError("zero_tolerance must be non-negative")

    denominator = baseline_error - ceiling_error
    if abs(denominator) <= zero_tolerance:
        return RecoveryResult(value=None, status="undefined_no_baseline_gap")
    if denominator < 0:
        return RecoveryResult(value=None, status="undefined_nonpositive_reference_gap")
    return RecoveryResult(
        value=(baseline_error - result_error) / denominator,
        status="defined",
    )

