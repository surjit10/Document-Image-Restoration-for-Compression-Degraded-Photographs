"""Metadata evidence and coordinate masks for classical JPEG repair.

This module deliberately stops before filtering and adaptive blending. Those
parameters require development data and must not be guessed from file headers.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import cv2
import numpy as np

from src.core.validation import validate_image_array
from src.dataset.jpeg_parser import ImageMetadata


class ArtifactRepairError(ValueError):
    """Raised for invalid artifact evidence, masks, or transforms."""


class EvidenceMode(StrEnum):
    QUANTIZATION_AWARE = "quantization_aware"
    METADATA_FREE_FALLBACK = "metadata_free_fallback"


@dataclass(frozen=True, slots=True)
class QuantizationSeverityConfig:
    """Natural-order DCT positions used for a raw quantization statistic."""

    high_frequency_positions: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        if not self.high_frequency_positions:
            raise ArtifactRepairError("at least one high-frequency position is required")
        if len(set(self.high_frequency_positions)) != len(self.high_frequency_positions):
            raise ArtifactRepairError("high-frequency positions must be unique")
        for position in self.high_frequency_positions:
            if (
                len(position) != 2
                or not all(isinstance(index, int) for index in position)
                or not all(0 <= index < 8 for index in position)
            ):
                raise ArtifactRepairError(
                    "high-frequency positions must contain integer (row, column) pairs in [0, 7]"
                )


@dataclass(frozen=True, slots=True)
class ArtifactEvidenceConfig:
    severity: QuantizationSeverityConfig
    jpeg_block_size: int
    source_boundary_width: int
    destination_neighborhood_radius: int

    def __post_init__(self) -> None:
        if self.jpeg_block_size != 8:
            raise ArtifactRepairError("jpeg_block_size must be 8 for JPEG DCT blocks")
        if self.source_boundary_width <= 0:
            raise ArtifactRepairError("source_boundary_width must be positive")
        if self.destination_neighborhood_radius < 0:
            raise ArtifactRepairError(
                "destination_neighborhood_radius must be non-negative"
            )


@dataclass(frozen=True, slots=True)
class ArtifactEvidence:
    mode: EvidenceMode
    raw_quantization_severity: float | None
    luminance_table_id: int | None
    transformed_block_mask: np.ndarray | None
    diagnostics: dict[str, Any]
    warnings: tuple[str, ...]


def luminance_quantization_table(
    metadata: ImageMetadata,
) -> tuple[int, np.ndarray]:
    """Resolve the first encoded component's table in Pillow natural order.

    Pillow converts the JPEG DQT zigzag stream into natural 8x8 order while
    parsing. The fourth value in each component-layer record is its table ID,
    so table 0 is never assumed to be luminance implicitly.
    """

    if metadata.format.upper() != "JPEG":
        raise ArtifactRepairError("source format is not JPEG")
    if metadata.color_mode not in {"L", "RGB"}:
        raise ArtifactRepairError(
            f"unsupported JPEG color mode for luminance evidence: {metadata.color_mode}"
        )
    if not metadata.jpeg_component_layers:
        raise ArtifactRepairError("JPEG component-to-table mapping is unavailable")
    if not metadata.jpeg_quantization_tables:
        raise ArtifactRepairError("JPEG quantization tables are unavailable")

    first_component = metadata.jpeg_component_layers[0]
    if len(first_component) != 4:
        raise ArtifactRepairError("JPEG component mapping must contain four values")
    table_id = int(first_component[3])
    values = metadata.jpeg_quantization_tables.get(str(table_id))
    if values is None:
        raise ArtifactRepairError(
            f"quantization table {table_id} referenced by luminance is unavailable"
        )
    table = np.asarray(values, dtype=np.float64)
    if table.shape != (64,):
        raise ArtifactRepairError("luminance quantization table must contain 64 values")
    if not np.isfinite(table).all() or np.any(table < 1) or np.any(table > 65535):
        raise ArtifactRepairError(
            "luminance quantization values must be finite integers in [1, 65535]"
        )
    if not np.equal(table, np.floor(table)).all():
        raise ArtifactRepairError("luminance quantization values must be integers")
    return table_id, table.reshape(8, 8)


def estimate_quantization_severity(
    luminance_table: np.ndarray, config: QuantizationSeverityConfig
) -> float:
    """Return the configured mean coefficient without mapping it to strength."""

    table = np.asarray(luminance_table, dtype=np.float64)
    if table.shape != (8, 8):
        raise ArtifactRepairError("luminance_table must have shape (8, 8)")
    if not np.isfinite(table).all() or np.any(table < 1):
        raise ArtifactRepairError("luminance_table must contain positive finite values")
    values = [table[row, column] for row, column in config.high_frequency_positions]
    severity = float(np.mean(np.asarray(values, dtype=np.float64)))
    if not np.isfinite(severity):
        raise ArtifactRepairError("quantization severity is not finite")
    return severity


def build_source_jpeg_block_mask(
    width: int,
    height: int,
    *,
    block_size: int,
    boundary_width: int,
) -> np.ndarray:
    """Mark internal JPEG block boundaries in received-image coordinates."""

    if width <= 0 or height <= 0:
        raise ArtifactRepairError("source dimensions must be positive")
    if block_size <= 1:
        raise ArtifactRepairError("block_size must be greater than one")
    if boundary_width <= 0:
        raise ArtifactRepairError("boundary_width must be positive")

    mask = np.zeros((height, width), dtype=np.uint8)
    offset = (boundary_width - 1) // 2
    for x in range(block_size, width, block_size):
        start = max(0, x - offset)
        mask[:, start : min(width, start + boundary_width)] = 255
    for y in range(block_size, height, block_size):
        start = max(0, y - offset)
        mask[start : min(height, start + boundary_width), :] = 255
    return mask


def transform_block_mask(
    source_mask: np.ndarray,
    source_to_canonical: np.ndarray,
    output_shape: tuple[int, int],
    *,
    neighborhood_radius: int,
) -> np.ndarray:
    """Warp source-grid boundaries with the exact geometry-stage transform."""

    validate_image_array(source_mask)
    if source_mask.ndim != 2:
        raise ArtifactRepairError("source block mask must be grayscale")
    transform = np.asarray(source_to_canonical, dtype=np.float64)
    if transform.shape != (3, 3) or not np.isfinite(transform).all():
        raise ArtifactRepairError("source_to_canonical must be a finite 3x3 matrix")
    if abs(float(np.linalg.det(transform))) <= 1e-14:
        raise ArtifactRepairError("source_to_canonical must be invertible")
    if len(output_shape) != 2 or output_shape[0] <= 0 or output_shape[1] <= 0:
        raise ArtifactRepairError("output_shape must contain positive height and width")
    if neighborhood_radius < 0:
        raise ArtifactRepairError("neighborhood_radius must be non-negative")

    output_height, output_width = output_shape
    transformed = cv2.warpPerspective(
        source_mask,
        transform,
        (output_width, output_height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    transformed = np.where(transformed > 0, 255, 0).astype(np.uint8)
    if neighborhood_radius:
        diameter = 2 * neighborhood_radius + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
        transformed = cv2.dilate(transformed, kernel)
    return transformed


def prepare_artifact_evidence(
    metadata: ImageMetadata | None,
    source_to_canonical: np.ndarray | None,
    output_shape: tuple[int, int],
    config: ArtifactEvidenceConfig,
) -> ArtifactEvidence:
    """Prepare observable evidence or declare a metadata-free fallback."""

    if len(output_shape) != 2 or output_shape[0] <= 0 or output_shape[1] <= 0:
        raise ArtifactRepairError("output_shape must contain positive height and width")

    if metadata is None:
        return _fallback_evidence("image metadata is unavailable")
    if source_to_canonical is None:
        return _fallback_evidence("source-to-canonical transform is unavailable")

    try:
        table_id, table = luminance_quantization_table(metadata)
        severity = estimate_quantization_severity(table, config.severity)
        source_mask = build_source_jpeg_block_mask(
            metadata.width,
            metadata.height,
            block_size=config.jpeg_block_size,
            boundary_width=config.source_boundary_width,
        )
        transformed_mask = transform_block_mask(
            source_mask,
            source_to_canonical,
            output_shape,
            neighborhood_radius=config.destination_neighborhood_radius,
        )
    except (ArtifactRepairError, cv2.error) as exc:
        return _fallback_evidence(str(exc), metadata=metadata)

    return ArtifactEvidence(
        mode=EvidenceMode.QUANTIZATION_AWARE,
        raw_quantization_severity=severity,
        luminance_table_id=table_id,
        transformed_block_mask=transformed_mask,
        diagnostics={
            "source_format": metadata.format,
            "source_width": metadata.width,
            "source_height": metadata.height,
            "luminance_table_id": table_id,
            "raw_quantization_severity": severity,
            "severity_mapping_applied": False,
            "pillow_sampling_code": metadata.pillow_sampling_code,
            "jpeg_block_size": config.jpeg_block_size,
            "source_boundary_width": config.source_boundary_width,
            "destination_neighborhood_radius": config.destination_neighborhood_radius,
            "transformed_boundary_pixel_count": int(
                np.count_nonzero(transformed_mask)
            ),
        },
        warnings=(),
    )


def _fallback_evidence(
    reason: str, *, metadata: ImageMetadata | None = None
) -> ArtifactEvidence:
    jpeg_metadata_missing = (
        metadata is None
        or metadata.format.upper() != "JPEG"
        or not metadata.jpeg_quantization_tables
        or not metadata.jpeg_component_layers
    )
    return ArtifactEvidence(
        mode=EvidenceMode.METADATA_FREE_FALLBACK,
        raw_quantization_severity=None,
        luminance_table_id=None,
        transformed_block_mask=None,
        diagnostics={
            "source_format": metadata.format if metadata is not None else None,
            "jpeg_metadata_missing": jpeg_metadata_missing,
            "quantization_aware_processing": False,
            "fallback_reason": reason,
        },
        warnings=(reason,),
    )
