"""Read image and JPEG header metadata without estimating missing values."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError
from PIL.JpegImagePlugin import get_sampling

from src.core.image_io import read_exif_orientation
from src.utils.hashing import sha256_file


class MetadataError(ValueError):
    """Raised when source image metadata cannot be read."""


@dataclass(frozen=True, slots=True)
class ImageMetadata:
    path: str
    sha256: str
    file_size_bytes: int
    format: str
    width: int
    height: int
    color_mode: str
    exif_present: bool
    icc_profile_present: bool
    jpeg_quantization_tables: dict[str, list[int]] | None
    jpeg_component_layers: list[list[int]] | None
    pillow_sampling_code: int | None
    # Width and height above are in stored layout; this tag makes them upright.
    exif_orientation: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_image_metadata(path: str | Path) -> ImageMetadata:
    """Extract observed metadata; unavailable JPEG fields remain ``None``."""

    image_path = Path(path)
    if not image_path.is_file():
        raise MetadataError(f"image file does not exist: {image_path}")
    try:
        with Image.open(image_path) as image:
            image.load()
            image_format = image.format or "UNKNOWN"
            quantization: dict[str, list[int]] | None = None
            component_layers: list[list[int]] | None = None
            sampling_code: int | None = None
            if image_format.upper() == "JPEG":
                raw_tables = getattr(image, "quantization", None)
                if raw_tables:
                    quantization = {
                        str(table_id): [int(value) for value in values]
                        for table_id, values in raw_tables.items()
                    }
                raw_layers = getattr(image, "layer", None)
                if raw_layers:
                    component_layers = [
                        [int(value) for value in layer] for layer in raw_layers
                    ]
                raw_sampling = get_sampling(image)
                sampling_code = int(raw_sampling) if raw_sampling is not None else None

            return ImageMetadata(
                path=str(image_path),
                sha256=sha256_file(image_path),
                file_size_bytes=image_path.stat().st_size,
                format=image_format,
                width=image.width,
                height=image.height,
                color_mode=image.mode,
                exif_present=bool(image.getexif()),
                icc_profile_present=bool(image.info.get("icc_profile")),
                jpeg_quantization_tables=quantization,
                jpeg_component_layers=component_layers,
                pillow_sampling_code=sampling_code,
                exif_orientation=read_exif_orientation(image),
            )
    except (OSError, UnidentifiedImageError) as exc:
        raise MetadataError(f"could not read image metadata for {image_path}: {exc}") from exc

