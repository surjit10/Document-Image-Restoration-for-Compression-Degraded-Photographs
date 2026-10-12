import pytest

from src.evaluation.recovery import recovery_fraction


def test_partial_recovery() -> None:
    result = recovery_fraction(
        ceiling_error=0.10,
        baseline_error=0.50,
        result_error=0.30,
    )
    assert result.value == pytest.approx(0.5)


def test_negative_and_greater_than_one_values_are_retained() -> None:
    worse = recovery_fraction(
        ceiling_error=0.10,
        baseline_error=0.50,
        result_error=0.70,
    )
    better_than_ceiling = recovery_fraction(
        ceiling_error=0.10,
        baseline_error=0.50,
        result_error=0.0,
    )
    assert worse.value == pytest.approx(-0.5)
    assert better_than_ceiling.value == pytest.approx(1.25)


def test_zero_baseline_gap_is_undefined() -> None:
    result = recovery_fraction(
        ceiling_error=0.20,
        baseline_error=0.20,
        result_error=0.10,
    )
    assert result.value is None
    assert result.status == "undefined_no_baseline_gap"


def test_baseline_better_than_original_has_no_interpretable_recovery() -> None:
    result = recovery_fraction(
        ceiling_error=0.50,
        baseline_error=0.20,
        result_error=0.10,
    )
    assert result.value is None
    assert result.status == "undefined_nonpositive_reference_gap"


def test_invalid_error_rate_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        recovery_fraction(
            ceiling_error=-0.1,
            baseline_error=0.2,
            result_error=0.1,
        )


def test_baseline_better_than_original_is_undefined() -> None:
    result = recovery_fraction(
        ceiling_error=0.30,
        baseline_error=0.10,
        result_error=0.05,
    )
    assert result.value is None
    assert result.status == "undefined_nonpositive_reference_gap"
