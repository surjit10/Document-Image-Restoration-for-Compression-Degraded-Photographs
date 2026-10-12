import numpy as np
import pytest

from src.evaluation.comparison import (
    DocumentScore,
    comparison_table,
    interaction_terms,
    stage_contrast,
)
from src.evaluation.fidelity import masked_fidelity
from src.evaluation.metrics import character_error_rate, word_error_rate


def _image(seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (40, 50, 3), dtype=np.uint8)


def test_identical_images_have_perfect_ssim_and_undefined_psnr() -> None:
    image = _image()
    mask = np.full(image.shape[:2], 255, dtype=np.uint8)
    result = masked_fidelity(image, image, mask, alignment_verified=True, ssim_window=7)
    assert result.ssim == pytest.approx(1.0)
    assert result.psnr_db is None and result.psnr_status == "undefined_zero_error"


def test_psnr_uses_only_valid_pixels() -> None:
    reference = np.full((20, 20), 100, dtype=np.uint8)
    test = reference.copy()
    test[:, 10:] = 0  # outside the valid region
    test[:, :10] = 110
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[:, :10] = 255
    result = masked_fidelity(reference, test, mask, alignment_verified=True, ssim_window=3)
    assert result.valid_pixel_count == 200
    assert result.psnr_db == pytest.approx(10 * np.log10(255**2 / 100))


def test_fidelity_is_unavailable_without_verified_alignment_or_shape() -> None:
    image = _image()
    mask = np.full(image.shape[:2], 255, dtype=np.uint8)
    assert masked_fidelity(image, image, mask, alignment_verified=False, ssim_window=7).status == (
        "unavailable_alignment_not_verified"
    )
    assert masked_fidelity(image, image[:30], mask, alignment_verified=True, ssim_window=7).status == (
        "unavailable_dimension_mismatch"
    )
    with pytest.raises(ValueError, match="odd"):
        masked_fidelity(image, image, mask, alignment_verified=True, ssim_window=4)


def _score(document: str, cer_errors: int, group: str | None = None) -> DocumentScore:
    reference = "abcdefghij"
    hypothesis = "X" * cer_errors + reference[cer_errors:]
    return DocumentScore(
        document, group or document,
        character_error_rate(reference, hypothesis),
        word_error_rate(reference, hypothesis),
        None, 10.0,
    )


def test_contrast_pairs_only_documents_valid_for_both() -> None:
    scores = {
        "C0": [_score("D1", 4), _score("D2", 4), _score("D3", 4)],
        "C3": [_score("D1", 2), _score("D2", 2)],
    }
    contrast = stage_contrast(scores, "C0", "C3", resamples=200, confidence=0.9, seed=1)
    assert contrast.paired_count == 2
    assert contrast.excluded_count == 1
    assert contrast.mean_cer_difference == pytest.approx(-0.2)
    empty = stage_contrast({"C0": scores["C0"]}, "C0", "C3", resamples=10, confidence=0.9, seed=1)
    assert empty.status == "unavailable_no_paired_documents"


def test_interaction_term_matches_definition() -> None:
    scores = {
        "C0": [_score("D1", 5)], "C3": [_score("D1", 3)],
        "C4": [_score("D1", 4)], "C34": [_score("D1", 1)],
    }
    # 0.1 - 0.3 - 0.4 + 0.5
    assert interaction_terms(scores) == {"D1": pytest.approx(-0.1)}


def test_comparison_table_marks_missing_configurations_unavailable() -> None:
    rows = comparison_table({"C0": [_score("D1", 1)]}, ["C0", "C3"], failures={"C3": 1})
    assert rows[0]["status"] == "available"
    assert rows[0]["cer"]["macro_mean"] == pytest.approx(0.1)
    assert rows[1] == {
        "configuration": "C3", "status": "unavailable_no_valid_results",
        "document_count": 0, "failed_count": 1,
    }
