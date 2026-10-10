"""Image loading and lossless output functions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from src.core.validation import ImageContractError, validate_image_array


class ImageIOError(ValueError):
    """Raised when an image cannot be decoded or stored safely."""


def load_rgb_image(path: str | Path) -> np.ndarray:
    """Decode an image as an RGB uint8 array."""

    image_path = Path(path)
    if not image_path.is_file():
        raise ImageIOError(f"image file does not exist: {image_path}")
    try:
        with Image.open(image_path) as decoded:
            decoded.load()
            image = np.asarray(decoded.convert("RGB"), dtype=np.uint8)
    except (OSError, UnidentifiedImageError) as exc:
        raise ImageIOError(f"could not decode image {image_path}: {exc}") from exc

    validate_image_array(image, allow_grayscale=False)
    return image


def save_png(path: str | Path, image: np.ndarray) -> None:
    """Store an RGB or grayscale uint8 image without lossy recompression."""

    output_path = Path(path)
    try:
        validate_image_array(image)
    except ImageContractError as exc:
        raise ImageIOError(f"cannot save invalid image: {exc}") from exc
    if output_path.suffix.lower() != ".png":
        raise ImageIOError("intermediate images must use the .png extension")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(output_path, format="PNG")

