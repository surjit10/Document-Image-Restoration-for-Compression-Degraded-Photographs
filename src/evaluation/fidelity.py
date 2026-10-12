"""Masked PSNR and SSIM, reported only for verified common-coordinate pairs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from src.core.validation import validate_image_array


LUMINANCE_REPRESENTATION = "bt601_luma_uint8"


@dataclass(frozen=True, slots=True)
class FidelityResult:
    status: str
    psnr_db: float | None
    psnr_status: str
    ssim: float | None
    valid_pixel_count: int
    ssim_valid_pixel_count: int
    representation: str = LUMINANCE_REPRESENTATION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _unavailable(reason: str) -> FidelityResult:
    return FidelityResult(reason, None, reason, None, 0, 0)


def _luminance(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image


def masked_fidelity(
    reference: np.ndarray,
    test: np.ndarray,
    valid_mask: np.ndarray,
    *,
    alignment_verified: bool,
    ssim_window: int,
) -> FidelityResult:
    """Compare luminance only where both images hold valid, aligned pixels.

    SSIM is averaged only over pixels whose whole window lies inside the
    valid mask, so border fill never contributes.
    """

    if ssim_window < 3 or ssim_window % 2 == 0:
        raise ValueError("ssim_window must be an odd integer of at least 3")
    if not alignment_verified:
        return _unavailable("unavailable_alignment_not_verified")
    validate_image_array(reference)
    validate_image_array(test)
    validate_image_array(valid_mask)
    if valid_mask.ndim != 2:
        raise ValueError("valid_mask must be two-dimensional")
    if reference.shape[:2] != test.shape[:2] or valid_mask.shape != reference.shape[:2]:
        return _unavailable("unavailable_dimension_mismatch")

    reference_luma = _luminance(reference)
    test_luma = _luminance(test)
    valid = valid_mask > 0
    valid_count = int(np.count_nonzero(valid))
    if valid_count == 0:
        return _unavailable("unavailable_empty_valid_mask")

    difference = reference_luma[valid].astype(np.float64) - test_luma[valid].astype(np.float64)
    mse = float(np.mean(difference**2))
    if mse == 0:
        psnr: float | None = None
        psnr_status = "undefined_zero_error"
    else:
        psnr = float(10.0 * np.log10(255.0**2 / mse))
        psnr_status = "defined"

    kernel = np.ones((ssim_window, ssim_window), dtype=np.uint8)
    interior = cv2.erode(valid.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    interior_count = int(np.count_nonzero(interior))
    ssim: float | None = None
    if interior_count and min(reference_luma.shape) >= ssim_window:
        _, ssim_map = structural_similarity(
            reference_luma, test_luma, win_size=ssim_window, data_range=255, full=True
        )
        ssim = float(np.mean(ssim_map[interior]))

    return FidelityResult(
        status="defined" if ssim is not None else "partial_ssim_unavailable",
        psnr_db=psnr,
        psnr_status=psnr_status,
        ssim=ssim,
        valid_pixel_count=valid_count,
        ssim_valid_pixel_count=interior_count,
    )
