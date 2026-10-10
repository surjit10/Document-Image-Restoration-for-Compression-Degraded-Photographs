from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from src.dataset.jpeg_parser import MetadataError, extract_image_metadata
from src.utils.hashing import sha256_file


def test_extracts_observed_jpeg_metadata(tmp_path: Path) -> None:
    path = tmp_path / "sample.jpg"
    image = np.zeros((9, 13, 3), dtype=np.uint8)
    image[:, :, 0] = 200
    Image.fromarray(image).save(path, format="JPEG", quality=73, subsampling=2)

    metadata = extract_image_metadata(path)
    assert metadata.format == "JPEG"
    assert (metadata.width, metadata.height) == (13, 9)
    assert metadata.file_size_bytes == path.stat().st_size
    assert metadata.sha256 == sha256_file(path)
    assert metadata.jpeg_quantization_tables is not None
    assert metadata.jpeg_component_layers is not None
    assert metadata.pillow_sampling_code is not None


def test_non_jpeg_fields_are_explicitly_unavailable(tmp_path: Path) -> None:
    path = tmp_path / "sample.png"
    Image.fromarray(np.zeros((4, 5), dtype=np.uint8)).save(path, format="PNG")
    metadata = extract_image_metadata(path)
    assert metadata.format == "PNG"
    assert metadata.jpeg_quantization_tables is None
    assert metadata.jpeg_component_layers is None
    assert metadata.pillow_sampling_code is None


def test_missing_image_fails_without_fabricated_metadata(tmp_path: Path) -> None:
    with pytest.raises(MetadataError, match="does not exist"):
        extract_image_metadata(tmp_path / "missing.jpg")

