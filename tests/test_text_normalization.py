import pytest

from src.evaluation.text_normalization import TextNormalizationPolicy, normalize_text


def test_normalization_obeys_explicit_policy() -> None:
    policy = TextNormalizationPolicy(
        unicode_form="NFC",
        preserve_case=False,
        collapse_whitespace=True,
        strip_outer_whitespace=True,
    )
    assert normalize_text("  CAFÉ\r\nTest  ", policy) == "café test"


def test_invalid_unicode_form_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported"):
        TextNormalizationPolicy(
            unicode_form="UNKNOWN",
            preserve_case=True,
            collapse_whitespace=False,
            strip_outer_whitespace=False,
        )

