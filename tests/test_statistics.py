import numpy as np
import pytest

from src.evaluation.metrics import character_error_rate
from src.evaluation.recovery import RecoveryResult
from src.evaluation.statistics import (
    classify_changes,
    paired_bootstrap_interval,
    summarize_error_rates,
    summarize_recovery,
)


def test_macro_and_micro_differ_by_weighting() -> None:
    short = character_error_rate("ab", "aX")            # 1/2
    long = character_error_rate("abcdefghij", "abcdefghij")  # 0/10
    empty = character_error_rate("", "x")
    summary = summarize_error_rates([short, long, empty])
    assert summary.defined_count == 2
    assert summary.undefined_count == 1
    assert summary.macro_mean == pytest.approx(0.25)
    assert summary.micro == pytest.approx(1 / 12)
    assert summary.median == pytest.approx(0.25)


def test_all_undefined_rates_have_no_statistics() -> None:
    summary = summarize_error_rates([character_error_rate("", "")])
    assert summary.macro_mean is None and summary.micro is None


def test_change_classification_uses_explicit_tolerance() -> None:
    counts = classify_changes([0.3, 0.3, 0.3, None], [0.1, 0.3005, 0.5, 0.2], tolerance=0.001)
    assert (counts.improved, counts.unchanged, counts.worsened, counts.undefined) == (1, 1, 1, 1)
    with pytest.raises(ValueError, match="paired"):
        classify_changes([0.1], [], tolerance=0.0)


def test_recovery_summary_counts_exclusions() -> None:
    summary = summarize_recovery(
        [
            RecoveryResult(0.5, "defined"),
            RecoveryResult(1.5, "defined"),
            RecoveryResult(None, "undefined_no_baseline_gap"),
            RecoveryResult(None, "undefined_no_baseline_gap"),
        ]
    )
    assert summary.defined_count == 2
    assert summary.mean == pytest.approx(1.0)
    assert summary.excluded_by_reason == {"undefined_no_baseline_gap": 2}


def test_bootstrap_is_seeded_and_brackets_the_mean() -> None:
    differences = np.linspace(-0.2, 0.0, 40)
    first = paired_bootstrap_interval(differences, resamples=2000, confidence=0.95, seed=3)
    second = paired_bootstrap_interval(differences, resamples=2000, confidence=0.95, seed=3)
    assert first == second
    assert first.lower < first.estimate < first.upper
    assert first.upper < 0


def test_group_bootstrap_resamples_whole_groups() -> None:
    differences = [1.0, 1.0, 1.0, -1.0]
    groups = ["G1", "G1", "G1", "G2"]
    interval = paired_bootstrap_interval(
        differences, resamples=500, confidence=0.9, seed=0, groups=groups
    )
    assert interval.unit_count == 2
    # Each resample mixes only whole groups, so means are limited to these values.
    assert interval.lower >= -1.0 and interval.upper <= 1.0
    with pytest.raises(ValueError, match="paired"):
        paired_bootstrap_interval([1.0], resamples=10, confidence=0.9, seed=0, groups=[])
