"""Corpus aggregation and paired document-level bootstrap intervals."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np

from src.evaluation.metrics import ErrorRateResult
from src.evaluation.recovery import RecoveryResult


@dataclass(frozen=True, slots=True)
class ErrorRateSummary:
    """Macro, micro, and spread statistics over defined per-document rates."""

    defined_count: int
    undefined_count: int
    macro_mean: float | None
    median: float | None
    first_quartile: float | None
    third_quartile: float | None
    micro: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize_error_rates(results: Sequence[ErrorRateResult]) -> ErrorRateSummary:
    """Macro mean of document rates and micro rate of pooled edit counts."""

    defined = [result for result in results if result.value is not None]
    undefined_count = len(results) - len(defined)
    if not defined:
        return ErrorRateSummary(0, undefined_count, None, None, None, None, None)
    values = np.asarray([result.value for result in defined], dtype=np.float64)
    total_reference = sum(result.reference_length for result in defined)
    total_distance = sum(result.edit_distance for result in defined)
    first, median, third = np.percentile(values, [25, 50, 75])
    return ErrorRateSummary(
        defined_count=len(defined),
        undefined_count=undefined_count,
        macro_mean=float(values.mean()),
        median=float(median),
        first_quartile=float(first),
        third_quartile=float(third),
        micro=total_distance / total_reference,
    )


@dataclass(frozen=True, slots=True)
class ChangeCounts:
    improved: int
    unchanged: int
    worsened: int
    undefined: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_changes(
    baseline: Sequence[float | None],
    result: Sequence[float | None],
    *,
    tolerance: float,
) -> ChangeCounts:
    """Count lower-is-better changes; |difference| <= tolerance is unchanged."""

    if len(baseline) != len(result):
        raise ValueError("baseline and result must be paired by document")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be non-negative and finite")
    improved = unchanged = worsened = undefined = 0
    for before, after in zip(baseline, result, strict=True):
        if before is None or after is None:
            undefined += 1
        elif after < before - tolerance:
            improved += 1
        elif after > before + tolerance:
            worsened += 1
        else:
            unchanged += 1
    return ChangeCounts(improved, unchanged, worsened, undefined)


@dataclass(frozen=True, slots=True)
class RecoverySummary:
    defined_count: int
    excluded_by_reason: dict[str, int]
    mean: float | None
    median: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize_recovery(results: Sequence[RecoveryResult]) -> RecoverySummary:
    """Aggregate defined recovery values and count every exclusion reason."""

    values = [result.value for result in results if result.value is not None]
    excluded = Counter(result.status for result in results if result.value is None)
    return RecoverySummary(
        defined_count=len(values),
        excluded_by_reason=dict(sorted(excluded.items())),
        mean=float(np.mean(values)) if values else None,
        median=float(np.median(values)) if values else None,
    )


@dataclass(frozen=True, slots=True)
class BootstrapInterval:
    estimate: float
    lower: float
    upper: float
    confidence: float
    resamples: int
    unit_count: int
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def paired_bootstrap_interval(
    differences: Sequence[float],
    *,
    resamples: int,
    confidence: float,
    seed: int,
    groups: Sequence[str] | None = None,
) -> BootstrapInterval:
    """Percentile interval for the mean paired per-document difference.

    When ``groups`` is supplied, whole source groups are resampled so that
    related documents never contribute independently.
    """

    values = np.asarray(differences, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("differences must be a non-empty finite sequence")
    if resamples <= 0:
        raise ValueError("resamples must be positive")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    if groups is None:
        unit_sums = values
        unit_counts = np.ones_like(values)
    else:
        if len(groups) != len(values):
            raise ValueError("groups must be paired with differences")
        labels = sorted(set(groups))
        index = {label: position for position, label in enumerate(labels)}
        unit_sums = np.zeros(len(labels), dtype=np.float64)
        unit_counts = np.zeros(len(labels), dtype=np.float64)
        for group, value in zip(groups, values, strict=True):
            unit_sums[index[group]] += value
            unit_counts[index[group]] += 1

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(unit_sums), size=(resamples, len(unit_sums)))
    means = unit_sums[draws].sum(axis=1) / unit_counts[draws].sum(axis=1)
    tail = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(means, [tail, 1.0 - tail])
    return BootstrapInterval(
        estimate=float(values.mean()),
        lower=float(lower),
        upper=float(upper),
        confidence=confidence,
        resamples=resamples,
        unit_count=len(unit_sums),
        seed=seed,
    )
