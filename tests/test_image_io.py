from pathlib import Path

import numpy as np
import pytest

from src.core.image_io import (
    EXIF_ORIENTATION_TAG,
    ImageIOError,
    load_rgb_image,
    orient_array,
    save_png,
    upright_size,
)


def test_png_round_trip_preserves_rgb_values(tmp_path: Path) -> None:
    image = np.array(
        [[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [17, 18, 19]]],
        dtype=np.uint8,
    )
    path = tmp_path / "image.png"
    save_png(path, image)
    loaded = load_rgb_image(path)
    np.testing.assert_array_equal(loaded, image)


def test_lossy_output_extension_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ImageIOError, match=".png"):
        save_png(tmp_path / "image.jpg", np.zeros((2, 2), dtype=np.uint8))


def test_missing_image_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(ImageIOError, match="does not exist"):
        load_rgb_image(tmp_path / "missing.png")



def _save_with_orientation(path: Path, image: np.ndarray, orientation: int) -> None:
    from PIL import Image

    exif = Image.Exif()
    exif[EXIF_ORIENTATION_TAG] = orientation
    Image.fromarray(image).save(path, format="PNG", exif=exif)


@pytest.mark.parametrize("orientation", range(1, 9))
def test_loading_applies_exif_orientation_like_pillow(tmp_path: Path, orientation: int) -> None:
    from PIL import Image, ImageOps

    stored = np.arange(5 * 3 * 3, dtype=np.uint8).reshape(5, 3, 3)
    path = tmp_path / "oriented.png"
    _save_with_orientation(path, stored, orientation)
    with Image.open(path) as image:
        expected = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    loaded = load_rgb_image(path)
    np.testing.assert_array_equal(loaded, expected)
    assert (loaded.shape[1], loaded.shape[0]) == upright_size(3, 5, orientation)


def test_orient_array_ignores_absent_and_unknown_orientation() -> None:
    image = np.arange(6, dtype=np.uint8).reshape(2, 3)
    np.testing.assert_array_equal(orient_array(image, None), image)
    np.testing.assert_array_equal(orient_array(image, 0), image)
    np.testing.assert_array_equal(orient_array(image, 3), image[::-1, ::-1])
