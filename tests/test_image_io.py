from pathlib import Path

import numpy as np
import pytest

from src.core.image_io import ImageIOError, load_rgb_image, save_png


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

