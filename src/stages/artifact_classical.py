"""Classical JPEG artifact repair driven by observed compression evidence.

Quantization tables and the source block grid are read from the transmitted
file and warped into canonical coordinates. An edge-preserving candidate is
then blended in with bounded, block-local, edge-protected strength. Filtering
and severity-mapping parameters require development data and are never
guessed from file headers.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from src.core.contracts import StageMethod, StageResult, StageStatus
from src.core.image_io import orient_array
from src.core.validation import validate_image_array
from src.dataset.jpeg_parser import ImageMetadata


class ArtifactRepairError(ValueError):
    """Raised for invalid artifact evidence, masks, or transforms."""


class EvidenceMode(StrEnum):
    QUANTIZATION_AWARE = "quantization_aware"
    METADATA_FREE_FALLBACK = "metadata_free_fallback"


class SeverityMappingMode(StrEnum):
    LINEAR_CLIPPED = "linear_clipped"
    FIXED_BASELINE = "fixed_baseline"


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
class SeverityMappingConfig:
    mode: SeverityMappingMode
    lower_bound: float | None
    upper_bound: float | None
    fixed_strength: float | None

    def __post_init__(self) -> None:
        if self.mode == SeverityMappingMode.LINEAR_CLIPPED:
            if self.lower_bound is None or self.upper_bound is None:
                raise ArtifactRepairError(
                    "linear severity mapping requires lower_bound and upper_bound"
                )
            if not np.isfinite(self.lower_bound) or not np.isfinite(self.upper_bound):
                raise ArtifactRepairError("severity bounds must be finite")
            if self.lower_bound < 0 or self.upper_bound <= self.lower_bound:
                raise ArtifactRepairError(
                    "severity bounds must satisfy 0 <= lower_bound < upper_bound"
                )
            if self.fixed_strength is not None:
                raise ArtifactRepairError(
                    "fixed_strength must be null for linear severity mapping"
                )
        elif self.mode == SeverityMappingMode.FIXED_BASELINE:
            if self.lower_bound is not None or self.upper_bound is not None:
                raise ArtifactRepairError(
                    "severity bounds must be null for fixed baseline mapping"
                )
            if (
                self.fixed_strength is None
                or not np.isfinite(self.fixed_strength)
                or not 0 <= self.fixed_strength <= 1
            ):
                raise ArtifactRepairError(
                    "fixed_strength must be in [0, 1] for fixed baseline mapping"
                )
        else:
            raise ArtifactRepairError(f"unsupported severity mapping mode: {self.mode}")


@dataclass(frozen=True, slots=True)
class ArtifactFilterConfig:
    severity_mapping: SeverityMappingConfig
    bilateral_diameter: int
    bilateral_sigma_color: float
    bilateral_sigma_space: float
    sobel_kernel_size: int
    edge_scale: float
    edge_protection_power: float
    maximum_blend_strength: float
    metadata_free_strength: float

    def __post_init__(self) -> None:
        if self.bilateral_diameter <= 0 or self.bilateral_diameter % 2 == 0:
            raise ArtifactRepairError("bilateral_diameter must be a positive odd integer")
        if self.bilateral_sigma_color <= 0 or not np.isfinite(
            self.bilateral_sigma_color
        ):
            raise ArtifactRepairError("bilateral_sigma_color must be positive and finite")
        if self.bilateral_sigma_space <= 0 or not np.isfinite(
            self.bilateral_sigma_space
        ):
            raise ArtifactRepairError("bilateral_sigma_space must be positive and finite")
        if self.sobel_kernel_size not in {1, 3, 5, 7}:
            raise ArtifactRepairError("sobel_kernel_size must be one of 1, 3, 5, or 7")
        if self.edge_scale <= 0 or not np.isfinite(self.edge_scale):
            raise ArtifactRepairError("edge_scale must be positive and finite")
        if self.edge_protection_power <= 0 or not np.isfinite(
            self.edge_protection_power
        ):
            raise ArtifactRepairError("edge_protection_power must be positive and finite")
        if not 0 <= self.maximum_blend_strength <= 1:
            raise ArtifactRepairError("maximum_blend_strength must be in [0, 1]")
        if not 0 <= self.metadata_free_strength <= 1:
            raise ArtifactRepairError("metadata_free_strength must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class ArtifactEvidence:
    mode: EvidenceMode
    raw_quantization_severity: float | None
    luminance_table_id: int | None
    transformed_block_mask: np.ndarray | None
    diagnostics: dict[str, Any]
    warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ArtifactRepair:
    image: np.ndarray
    filtered_candidate: np.ndarray
    edge_strength: np.ndarray
    alpha: np.ndarray
    diagnostics: dict[str, Any]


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


def map_quantization_severity(
    raw_severity: float, config: SeverityMappingConfig
) -> float:
    """Map a raw statistic to a bounded strength using an explicit policy."""

    if not np.isfinite(raw_severity) or raw_severity < 0:
        raise ArtifactRepairError("raw_severity must be non-negative and finite")
    if config.mode == SeverityMappingMode.FIXED_BASELINE:
        assert config.fixed_strength is not None
        return float(config.fixed_strength)
    assert config.lower_bound is not None
    assert config.upper_bound is not None
    scaled = (raw_severity - config.lower_bound) / (
        config.upper_bound - config.lower_bound
    )
    return float(np.clip(scaled, 0.0, 1.0))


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
        # The block grid lives in stored layout; decoded input is upright.
        source_mask = orient_array(source_mask, metadata.exif_orientation)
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
            "exif_orientation": metadata.exif_orientation,
            "jpeg_block_size": config.jpeg_block_size,
            "source_boundary_width": config.source_boundary_width,
            "destination_neighborhood_radius": config.destination_neighborhood_radius,
            "transformed_boundary_pixel_count": int(
                np.count_nonzero(transformed_mask)
            ),
        },
        warnings=(),
    )


def calculate_edge_strength(
    image: np.ndarray, config: ArtifactFilterConfig
) -> np.ndarray:
    """Calculate a configured [0, 1] Sobel magnitude for edge protection."""

    validate_image_array(image)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    gray_float = gray.astype(np.float64)
    gradient_x = cv2.Sobel(
        gray_float,
        cv2.CV_64F,
        1,
        0,
        ksize=config.sobel_kernel_size,
        borderType=cv2.BORDER_REFLECT,
    )
    gradient_y = cv2.Sobel(
        gray_float,
        cv2.CV_64F,
        0,
        1,
        ksize=config.sobel_kernel_size,
        borderType=cv2.BORDER_REFLECT,
    )
    magnitude = np.hypot(gradient_x, gradient_y)
    return np.clip(magnitude / config.edge_scale, 0.0, 1.0)


def create_filtered_candidate(
    image: np.ndarray, config: ArtifactFilterConfig
) -> np.ndarray:
    """Create an edge-preserving candidate without replacing the input."""

    validate_image_array(image)
    candidate = cv2.bilateralFilter(
        image,
        d=config.bilateral_diameter,
        sigmaColor=config.bilateral_sigma_color,
        sigmaSpace=config.bilateral_sigma_space,
        borderType=cv2.BORDER_REFLECT,
    )
    validate_image_array(candidate)
    return candidate


def calculate_blending_map(
    evidence: ArtifactEvidence,
    edge_strength: np.ndarray,
    config: ArtifactFilterConfig,
) -> tuple[np.ndarray, float]:
    """Calculate bounded alpha with block locality and text-edge protection."""

    edges = np.asarray(edge_strength, dtype=np.float64)
    if edges.ndim != 2 or not np.isfinite(edges).all():
        raise ArtifactRepairError("edge_strength must be a finite two-dimensional array")
    if np.any(edges < 0) or np.any(edges > 1):
        raise ArtifactRepairError("edge_strength must be bounded to [0, 1]")

    if evidence.mode == EvidenceMode.QUANTIZATION_AWARE:
        if evidence.raw_quantization_severity is None:
            raise ArtifactRepairError(
                "quantization-aware evidence requires a raw severity"
            )
        if evidence.transformed_block_mask is None:
            raise ArtifactRepairError(
                "quantization-aware evidence requires a transformed block mask"
            )
        validate_image_array(evidence.transformed_block_mask)
        if evidence.transformed_block_mask.shape != edges.shape:
            raise ArtifactRepairError(
                "transformed block mask must match the processed image dimensions"
            )
        spatial_weight = evidence.transformed_block_mask.astype(np.float64) / 255.0
        severity_strength = map_quantization_severity(
            evidence.raw_quantization_severity, config.severity_mapping
        )
    elif evidence.mode == EvidenceMode.METADATA_FREE_FALLBACK:
        spatial_weight = np.ones(edges.shape, dtype=np.float64)
        severity_strength = config.metadata_free_strength
    else:
        raise ArtifactRepairError(f"unsupported evidence mode: {evidence.mode}")

    edge_protection = np.power(1.0 - edges, config.edge_protection_power)
    alpha = (
        config.maximum_blend_strength
        * severity_strength
        * spatial_weight
        * edge_protection
    )
    return np.clip(alpha, 0.0, config.maximum_blend_strength), severity_strength


def repair_artifacts_classical(
    image: np.ndarray,
    evidence: ArtifactEvidence,
    config: ArtifactFilterConfig,
) -> ArtifactRepair:
    """Blend an edge-preserving candidate with explicit bounded strength."""

    validate_image_array(image)
    edge_strength = calculate_edge_strength(image, config)
    candidate = create_filtered_candidate(image, config)
    alpha, severity_strength = calculate_blending_map(evidence, edge_strength, config)

    alpha_channels = alpha[:, :, None] if image.ndim == 3 else alpha
    blended = (
        (1.0 - alpha_channels) * image.astype(np.float64)
        + alpha_channels * candidate.astype(np.float64)
    )
    output = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    validate_image_array(output)
    return ArtifactRepair(
        image=output,
        filtered_candidate=candidate,
        edge_strength=edge_strength,
        alpha=alpha,
        diagnostics={
            **evidence.diagnostics,
            "evidence_mode": evidence.mode.value,
            "severity_mapping_mode": config.severity_mapping.mode.value,
            "mapped_severity_strength": severity_strength,
            "maximum_blend_strength": config.maximum_blend_strength,
            "alpha_min": float(alpha.min()),
            "alpha_max": float(alpha.max()),
            "alpha_mean": float(alpha.mean()),
            "bilateral_diameter": config.bilateral_diameter,
            "bilateral_sigma_color": config.bilateral_sigma_color,
            "bilateral_sigma_space": config.bilateral_sigma_space,
            "sobel_kernel_size": config.sobel_kernel_size,
            "edge_scale": config.edge_scale,
            "edge_protection_power": config.edge_protection_power,
        },
    )


def process_artifact_repair(
    image: np.ndarray,
    evidence: ArtifactEvidence,
    config: ArtifactFilterConfig,
) -> StageResult:
    """Run classical repair with observable success or fallback status."""

    started = perf_counter()
    try:
        repair = repair_artifacts_classical(image, evidence, config)
    except (ArtifactRepairError, cv2.error, FloatingPointError) as exc:
        return StageResult(
            image=None,
            status=StageStatus.FAILED,
            method=StageMethod.CLASSICAL,
            runtime_ms=(perf_counter() - started) * 1000.0,
            warnings=[str(exc)],
            diagnostics={"evidence_mode": evidence.mode.value},
        )

    diagnostic_images = {
        "artifact_filtered_candidate": repair.filtered_candidate,
        "artifact_edge_strength": np.clip(
            np.rint(repair.edge_strength * 255.0), 0, 255
        ).astype(np.uint8),
        "artifact_blending_alpha": np.clip(
            np.rint(repair.alpha * 255.0), 0, 255
        ).astype(np.uint8),
    }
    if evidence.transformed_block_mask is not None:
        diagnostic_images["jpeg_block_boundary_mask"] = (
            evidence.transformed_block_mask.copy()
        )
    return StageResult(
        image=repair.image,
        status=(
            StageStatus.SUCCESS
            if evidence.mode == EvidenceMode.QUANTIZATION_AWARE
            else StageStatus.FALLBACK
        ),
        method=StageMethod.CLASSICAL,
        runtime_ms=(perf_counter() - started) * 1000.0,
        warnings=list(evidence.warnings),
        diagnostics=repair.diagnostics,
        diagnostic_images=diagnostic_images,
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
