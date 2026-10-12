"""Observed original-to-transmitted channel changes, never assumed values."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from src.core.image_io import upright_size
from src.dataset.jpeg_parser import ImageMetadata


@dataclass(frozen=True, slots=True)
class ChannelComparison:
    """Descriptive measurements; ``None`` means the field could not be compared.

    Width, height, and resolution ratios use upright (EXIF-oriented) sizes.
    """

    bytes_identical: bool
    size_ratio: float
    resolution_ratio: float
    width_ratio: float
    height_ratio: float
    dimensions_changed: bool
    format_changed: bool
    quantization_tables_changed: bool | None
    chroma_sampling_changed: bool | None
    original_sampling_code: int | None
    transmitted_sampling_code: int | None
    original_exif_orientation: int | None
    transmitted_exif_orientation: int | None
    exif_removed: bool
    icc_profile_removed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _both_jpeg(original: ImageMetadata, transmitted: ImageMetadata) -> bool:
    return original.format.upper() == "JPEG" and transmitted.format.upper() == "JPEG"


def compare_channel(
    original: ImageMetadata, transmitted: ImageMetadata
) -> ChannelComparison:
    """Describe what the channel changed between two extracted metadata records."""

    if original.file_size_bytes <= 0 or original.width <= 0 or original.height <= 0:
        raise ValueError("original metadata must have positive size and dimensions")

    quantization_changed: bool | None = None
    sampling_changed: bool | None = None
    if _both_jpeg(original, transmitted):
        if (
            original.jpeg_quantization_tables is not None
            and transmitted.jpeg_quantization_tables is not None
        ):
            quantization_changed = (
                original.jpeg_quantization_tables
                != transmitted.jpeg_quantization_tables
            )
        if (
            original.pillow_sampling_code is not None
            and transmitted.pillow_sampling_code is not None
        ):
            sampling_changed = (
                original.pillow_sampling_code != transmitted.pillow_sampling_code
            )

    original_width, original_height = upright_size(
        original.width, original.height, original.exif_orientation
    )
    transmitted_width, transmitted_height = upright_size(
        transmitted.width, transmitted.height, transmitted.exif_orientation
    )
    return ChannelComparison(
        bytes_identical=original.sha256 == transmitted.sha256,
        size_ratio=transmitted.file_size_bytes / original.file_size_bytes,
        resolution_ratio=(transmitted_width * transmitted_height)
        / (original_width * original_height),
        width_ratio=transmitted_width / original_width,
        height_ratio=transmitted_height / original_height,
        dimensions_changed=(
            (original_width, original_height) != (transmitted_width, transmitted_height)
        ),
        format_changed=original.format.upper() != transmitted.format.upper(),
        quantization_tables_changed=quantization_changed,
        chroma_sampling_changed=sampling_changed,
        original_sampling_code=original.pillow_sampling_code,
        transmitted_sampling_code=transmitted.pillow_sampling_code,
        original_exif_orientation=original.exif_orientation,
        transmitted_exif_orientation=transmitted.exif_orientation,
        exif_removed=original.exif_present and not transmitted.exif_present,
        icc_profile_removed=(
            original.icc_profile_present and not transmitted.icc_profile_present
        ),
    )
