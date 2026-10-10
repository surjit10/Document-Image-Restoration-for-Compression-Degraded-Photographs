"""Validation helpers for shared image contracts."""

from __future__ import annotations

import numpy as np


class ImageContractError(ValueError):
    """Raised when an array violates the project's image contract."""


def validate_image_array(image: np.ndarray, *, allow_grayscale: bool = True) -> None:
    """Validate an in-memory image without modifying it.

    Valid images are RGB ``uint8`` arrays with shape ``(H, W, 3)``. Grayscale
    ``(H, W)`` arrays are accepted when ``allow_grayscale`` is true.
    """

    if not isinstance(image, np.ndarray):
        raise ImageContractError("image must be a numpy.ndarray")
    if image.dtype != np.uint8:
        raise ImageContractError(f"image dtype must be uint8, got {image.dtype}")
    if image.size == 0:
        raise ImageContractError("image must not be empty")

    is_grayscale = image.ndim == 2
    is_rgb = image.ndim == 3 and image.shape[2] == 3
    if not is_rgb and not (allow_grayscale and is_grayscale):
        expected = "(H, W, 3) RGB or (H, W) grayscale" if allow_grayscale else "(H, W, 3) RGB"
        raise ImageContractError(f"image shape must be {expected}; got {image.shape}")

    if image.shape[0] <= 0 or image.shape[1] <= 0:
        raise ImageContractError("image height and width must be positive")

