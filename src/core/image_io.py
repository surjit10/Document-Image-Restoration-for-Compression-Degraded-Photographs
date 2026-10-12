"""Image loading and lossless output functions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from src.core.validation import ImageContractError, validate_image_array


EXIF_ORIENTATION_TAG = 0x0112
# The stored-to-upright operation for each EXIF orientation, matching Pillow's
# ImageOps.exif_transpose. Orientation 1 and unknown values need no change.
ORIENTATION_TRANSPOSES = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}
TRANSPOSED_ORIENTATIONS = {5, 6, 7, 8}


class ImageIOError(ValueError):
    """Raised when an image cannot be decoded or stored safely."""


def read_exif_orientation(image: Image.Image) -> int | None:
    """Return the EXIF orientation tag of an open image, or ``None`` if absent."""

    value = image.getexif().get(EXIF_ORIENTATION_TAG)
    return int(value) if value is not None else None


def upright_size(width: int, height: int, orientation: int | None) -> tuple[int, int]:
    """Return (width, height) after applying an EXIF orientation."""

    if orientation in TRANSPOSED_ORIENTATIONS:
        return height, width
    return width, height


def orient_array(image: np.ndarray, orientation: int | None) -> np.ndarray:
    """Apply an EXIF orientation to a stored-layout uint8 array."""

    validate_image_array(image)
    method = ORIENTATION_TRANSPOSES.get(orientation) if orientation is not None else None
    if method is None:
        return image.copy()
    return np.asarray(Image.fromarray(image).transpose(method), dtype=np.uint8)


def load_rgb_image(path: str | Path) -> np.ndarray:
    """Decode an image as an upright RGB uint8 array.

    Phone cameras often store pixels sideways with an EXIF orientation tag.
    The tag is applied here so every consumer sees the page as displayed.
    """

    image_path = Path(path)
    if not image_path.is_file():
        raise ImageIOError(f"image file does not exist: {image_path}")
    try:
        with Image.open(image_path) as decoded:
            decoded.load()
            orientation = read_exif_orientation(decoded)
            image = np.asarray(decoded.convert("RGB"), dtype=np.uint8)
    except (OSError, UnidentifiedImageError) as exc:
        raise ImageIOError(f"could not decode image {image_path}: {exc}") from exc

    validate_image_array(image, allow_grayscale=False)
    return orient_array(image, orientation)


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
