from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from src.dataset.jpeg_parser import ImageMetadata, extract_image_metadata
from src.stages.artifact_classical import (
    ArtifactEvidenceConfig,
    ArtifactRepairError,
    EvidenceMode,
    QuantizationSeverityConfig,
    build_source_jpeg_block_mask,
    estimate_quantization_severity,
    luminance_quantization_table,
    prepare_artifact_evidence,
    transform_block_mask,
)
from src.stages.homography import estimate_homography, project_points


POSITIONS = ((7, 7), (7, 6), (6, 7), (6, 6))


def _config(*, radius: int = 1) -> ArtifactEvidenceConfig:
    return ArtifactEvidenceConfig(
        severity=QuantizationSeverityConfig(high_frequency_positions=POSITIONS),
        jpeg_block_size=8,
        source_boundary_width=1,
        destination_neighborhood_radius=radius,
    )


def _metadata(
    *,
    image_format: str = "JPEG",
    tables: dict[str, list[int]] | None = None,
    layers: list[list[int]] | None = None,
) -> ImageMetadata:
    return ImageMetadata(
        path="synthetic",
        sha256="0" * 64,
        file_size_bytes=1,
        format=image_format,
        width=24,
        height=24,
        color_mode="RGB",
        exif_present=False,
        icc_profile_present=False,
        jpeg_quantization_tables=tables,
        jpeg_component_layers=layers,
        pillow_sampling_code=2 if image_format == "JPEG" else None,
    )


def test_luminance_table_uses_component_mapping_not_table_zero() -> None:
    table_zero = [3] * 64
    table_three = list(range(1, 65))
    metadata = _metadata(
        tables={"0": table_zero, "3": table_three},
        layers=[[1, 2, 2, 3], [2, 1, 1, 0], [3, 1, 1, 0]],
    )
    table_id, table = luminance_quantization_table(metadata)
    assert table_id == 3
    np.testing.assert_array_equal(table, np.asarray(table_three).reshape(8, 8))
    assert estimate_quantization_severity(table, _config().severity) == pytest.approx(
        np.mean([64, 63, 56, 55])
    )


def test_real_jpeg_quantization_statistic_increases_with_compression(
    tmp_path: Path,
) -> None:
    pixels = np.tile(np.arange(128, dtype=np.uint8), (96, 1))
    rgb = np.repeat(pixels[:, :, None], 3, axis=2)
    high_quality = tmp_path / "quality_90.jpg"
    low_quality = tmp_path / "quality_25.jpg"
    Image.fromarray(rgb).save(high_quality, quality=90)
    Image.fromarray(rgb).save(low_quality, quality=25)

    high_id, high_table = luminance_quantization_table(
        extract_image_metadata(high_quality)
    )
    low_id, low_table = luminance_quantization_table(
        extract_image_metadata(low_quality)
    )
    assert high_id == low_id == 0
    assert estimate_quantization_severity(
        low_table, _config().severity
    ) > estimate_quantization_severity(high_table, _config().severity)


def test_source_mask_marks_only_internal_eight_pixel_boundaries() -> None:
    mask = build_source_jpeg_block_mask(
        19, 18, block_size=8, boundary_width=1
    )
    assert mask.dtype == np.uint8
    assert np.all(mask[:, 8] == 255)
    assert np.all(mask[:, 16] == 255)
    assert np.all(mask[8, :] == 255)
    assert np.all(mask[16, :] == 255)
    assert mask[0, 0] == 0
    assert mask[7, 7] == 0


def test_identity_mask_transform_is_exact_without_neighborhood() -> None:
    source = build_source_jpeg_block_mask(
        24, 16, block_size=8, boundary_width=1
    )
    transformed = transform_block_mask(
        source, np.eye(3), source.shape, neighborhood_radius=0
    )
    np.testing.assert_array_equal(transformed, source)


def test_projective_mask_follows_source_to_canonical_coordinates() -> None:
    source = build_source_jpeg_block_mask(
        24, 24, block_size=8, boundary_width=1
    )
    source_corners = np.array(
        [[0, 0], [23, 0], [23, 23], [0, 23]], dtype=np.float64
    )
    destination_corners = np.array(
        [[3, 2], [29, 1], [27, 28], [1, 25]], dtype=np.float64
    )
    transform = estimate_homography(source_corners, destination_corners)
    transformed = transform_block_mask(
        source, transform, (30, 32), neighborhood_radius=2
    )

    boundary_points = np.array([[8, 8], [16, 8], [8, 16], [16, 16]], dtype=np.float64)
    projected = project_points(boundary_points, transform)
    for x, y in projected:
        rounded_x, rounded_y = int(round(x)), int(round(y))
        assert transformed[rounded_y, rounded_x] == 255
    assert transformed[29, 31] == 0


def test_preparation_is_quantization_aware_only_with_complete_evidence() -> None:
    metadata = _metadata(
        tables={"2": [10] * 64},
        layers=[[1, 2, 2, 2], [2, 1, 1, 2], [3, 1, 1, 2]],
    )
    evidence = prepare_artifact_evidence(metadata, np.eye(3), (24, 24), _config())
    assert evidence.mode == EvidenceMode.QUANTIZATION_AWARE
    assert evidence.raw_quantization_severity == 10.0
    assert evidence.luminance_table_id == 2
    assert evidence.transformed_block_mask is not None
    assert evidence.diagnostics["severity_mapping_applied"] is False


@pytest.mark.parametrize(
    ("metadata", "transform", "reason"),
    [
        (None, np.eye(3), "metadata is unavailable"),
        (_metadata(image_format="PNG"), np.eye(3), "not JPEG"),
        (_metadata(tables=None, layers=None), np.eye(3), "mapping is unavailable"),
        (
            _metadata(tables={"0": [10] * 64}, layers=[[1, 1, 1, 0]]),
            None,
            "transform is unavailable",
        ),
    ],
)
def test_missing_evidence_has_explicit_metadata_free_fallback(
    metadata: ImageMetadata | None,
    transform: np.ndarray | None,
    reason: str,
) -> None:
    evidence = prepare_artifact_evidence(metadata, transform, (24, 24), _config())
    assert evidence.mode == EvidenceMode.METADATA_FREE_FALLBACK
    assert evidence.raw_quantization_severity is None
    assert evidence.transformed_block_mask is None
    assert reason in evidence.warnings[0]
    assert evidence.diagnostics["quantization_aware_processing"] is False


def test_invalid_severity_positions_and_transform_are_rejected() -> None:
    with pytest.raises(ArtifactRepairError, match=r"\[0, 7\]"):
        QuantizationSeverityConfig(high_frequency_positions=((8, 0),))
    with pytest.raises(ArtifactRepairError, match="must be 8"):
        ArtifactEvidenceConfig(
            severity=QuantizationSeverityConfig(high_frequency_positions=POSITIONS),
            jpeg_block_size=16,
            source_boundary_width=1,
            destination_neighborhood_radius=0,
        )
    source = np.zeros((8, 8), dtype=np.uint8)
    with pytest.raises(ArtifactRepairError, match="invertible"):
        transform_block_mask(source, np.zeros((3, 3)), (8, 8), neighborhood_radius=0)
